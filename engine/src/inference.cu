#include "inference.cuh"
#include "global.hpp"

// for 16 channels each it will be 2KB (3x3 * 16x16) for each layer.
// Output channel, input channel, hieght, width

// load tile into shared, halo cells cached

// multi channel
// spawn output channel x board size threads. each will compute there own. 
// each thread wil need to do 256 convolutions themselves.
// filters always same so they will always essetnialily stay in constant cache memory (BIG SAVE)


// Batching 
// pushing boards into zed direcions
// I is now [BATCH][CHANNEL_COUNT][board_size][board_size]
// O is now [BATCH][CHANNEL_COUNT][board_size][board_size]
// we simply need to create an offset for the size of the boards * channel_count into the zed direction.
// z is best direction since across channels we are not mixing and no need for boundary checks.

template<int tile_size, int r>
__global__ void ConvLayer(float* I, float* P, const float* body_filters)
{  
    // global variables
    constexpr int kernel_width = 2 * r + 1;
    const int board_area = BOARD_SIZE * BOARD_SIZE;
    const int y = blockDim.y * blockIdx.y + threadIdx.y;
    const int x = blockDim.x * blockIdx.x + threadIdx.x;
    const int board_id = blockIdx.z / CHANNEL_COUNT;
    const int filter_id = blockIdx.z % CHANNEL_COUNT;

    int channel_offset = 0; 
    const int board_offset = board_id * CHANNEL_COUNT * board_area;  

    const bool valid = x < BOARD_SIZE && y < BOARD_SIZE;
   
    __shared__ float tile_s[tile_size][tile_size];
    
    float p_val = 0.0f;
    // Slide across channels into z directions
    for (int channel_id{}; channel_id < CHANNEL_COUNT; channel_id++)
    {
        // load tile into shared mem
        // each thread loads itself if inside board bounds, else 0
        if (valid)
        {
            tile_s[threadIdx.y][threadIdx.x] = I[board_offset + channel_offset + (y * BOARD_SIZE + x)];
        }
        else
        {
            tile_s[threadIdx.y][threadIdx.x] = 0.0f;
        }
    
        __syncthreads();
        
        if (valid)
        {
            // threads are no legal they can all perform a convolution.
            for (int row = -r;  row <= r; row++)
            {
                // skip rows too far .
                if (row + y < 0 || row + y >= BOARD_SIZE) { continue; }
                for (int col = -r; col <= r; col++)
                {
                    // skip columns to far out.
                    if (col + x < 0 || col + x >= BOARD_SIZE) { continue; }
                    
                    const int filter_offset = ((filter_id * CHANNEL_COUNT + channel_id) * kernel_width + (row + r)) * kernel_width + (col + r);

                    float input_val;

                    // Local varaibles, for finding the neighor in tile.
                    int local_x = threadIdx.x + col;
                    int local_y = threadIdx.y + row;
        
                    // if idx is in shared mem grab it if its halo cell load from global
                    if (local_x >= 0 && local_x < tile_size &&
                        local_y >= 0 && local_y < tile_size)
                    {
                        input_val = tile_s[local_y][local_x];
                    }
                    else
                    {
                        input_val = I[board_offset + channel_offset + ((y + row) * BOARD_SIZE + (x + col))];
                    }
        
                    p_val += input_val * body_filters[filter_offset];
                }
            }
        }
        __syncthreads();
        channel_offset += board_area;
    }

    if (valid)
    {
        P[(blockIdx.z * board_area) + (y * BOARD_SIZE + x)] = p_val;
    }
}


__global__ void BatchNorm(float* O, const float* scale, const float* shift, int batch_size)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;      
    int z = blockDim.z * blockIdx.z + threadIdx.z;
    int o_channel = z % CHANNEL_COUNT;

    if (x >= BOARD_SIZE || y >= BOARD_SIZE || z >= batch_size * CHANNEL_COUNT)
    {
        return;
    }

    O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x] = (O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x]) * scale[o_channel] + shift[o_channel];
}

__global__ void ReLU(float* O, int batch_size)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;      
    int z = blockDim.z * blockIdx.z + threadIdx.z;

    if (x >= BOARD_SIZE || y >= BOARD_SIZE || z >= batch_size * CHANNEL_COUNT)
    {
        return;
    }

    if (O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x] < 0)
    {
        O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x] = 0;
    }
}


__global__ void ShortcutAdd(float* I, float* O, int batch_size)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;      
    int z = blockDim.z * blockIdx.z + threadIdx.z;

    if (x >= BOARD_SIZE || y >= BOARD_SIZE || z >= batch_size * CHANNEL_COUNT)
    {
        return;
    }

    O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x] = O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x] + 
                                                              I[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x];
}


// hadnles the calling of kerenls, loading weights for each block.
// Curren block structure is conv3x3 -> bn -> relu -> conv3x3 -> bn -> conv1x1 -> shortcut -> relu

constexpr int conv_size = CHANNEL_COUNT * CHANNEL_COUNT * KERNEL_SIZE * KERNEL_SIZE;
constexpr int conv1x1_size = CHANNEL_COUNT * CHANNEL_COUNT;
constexpr int bn_size = 2 * CHANNEL_COUNT;
constexpr int block_weights = 2 * conv_size + 2 * bn_size + conv1x1_size;


void Network::ResidualBlock(int layer)
{
    // start of the weights
    const float* weight_ptr = weights_d_ + sections_[GONN::BODY].offset + (layer * CHANNEL_COUNT * KERNEL_SIZE * KERNEL_SIZE);

    constexpr int grid_dim = (BOARD_SIZE + TILE_SIZE - 1) / TILE_SIZE;

    dim3 grid_size(grid_dim, grid_dim, BATCH_SIZE * CHANNEL_COUNT);
    dim3 block_size(TILE_SIZE, TILE_SIZE, 1);

    // compute Conv 1
    ConvLayer<TILE_SIZE, KERNEL_SIZE / 2><<<grid_size, block_size>>>(buffer_a_, buffer_b_, weight_ptr);
    weight_ptr += conv_size;

    BatchNorm<<<grid_size, block_size>>>(buffer_b_, weight_ptr, weight_ptr + CHANNEL_COUNT, BATCH_SIZE);
    weight_ptr += bn_size;

    ReLU<<<grid_size, block_size>>>(buffer_b_, BATCH_SIZE);


    // compute Conv 2
    ConvLayer<TILE_SIZE, KERNEL_SIZE / 2><<<grid_size, block_size>>>(buffer_b_, buffer_c_, weight_ptr);
    weight_ptr += conv_size;

    BatchNorm<<<grid_size, block_size>>>(buffer_c_, weight_ptr, weight_ptr + CHANNEL_COUNT, BATCH_SIZE);
    weight_ptr += bn_size;


    // Shortcut and relu
    ConvLayer<TILE_SIZE, 0><<<grid_size, block_size>>>(buffer_c_, buffer_b_, weight_ptr);

    ShortcutAdd<<<grid_size, block_size>>>(buffer_b_, buffer_a_, BATCH_SIZE);
    ReLU<<<grid_size, block_size>>>(buffer_a_, BATCH_SIZE);
};
