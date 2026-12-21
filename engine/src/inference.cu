constexpr int KERNEL_SIZE = 3;
constexpr int CHANNEL_COUNT = 16;
constexpr int BOARD_SIZE = 9;

// for 16 channels each it will be 2KB (3x3 * 16x16) for each layer.
// Output channel, input channel, hieght, width
__constant__ float body_filters[CHANNEL_COUNT][CHANNEL_COUNT][KERNEL_SIZE][KERNEL_SIZE];
__constant__ float batch_norm[CHANNEL_COUNT][CHANNEL_COUNT];

// load tile into shared, halo cells cached

// multi channel
// spawn output channel x board size threads. each will compute there own. 
// each thread wil need to do 256 convolutions themselves.
// filters always same so they will always essetnially stay in constant cache memory (BIG SAVE)


// Batching 
// pushing boards into zed direcions
// I is now [BATCH][CHANNEL_COUNT][board_size][board_size]
// O is now [BATCH][CHANNEL_COUNT][board_size][board_size]
// we simply need to create an offset for the size of the boards * channel_count into the zed direction.
// z is best direction since across channels we are not mixing and no need for boundary checks.

template<int tile_size>
__global__ void ConvLayer(float* I, float* P, int r, const int board_height, const int board_width)
{   
    // global variables
    const int board_size = board_height * board_width;
    const int y = blockDim.y * blockIdx.y + threadIdx.y;
    const int x = blockDim.x * blockIdx.x + threadIdx.x;
    const int board_id = blockIdx.z / CHANNEL_COUNT;
    const int filter_id = blockIdx.z % CHANNEL_COUNT;

    int channel_offset = 0; 
    const int board_offset = board_id * CHANNEL_COUNT * board_size;  

    const bool valid = x < board_width && y < board_height;
   
    __shared__ float tile_s[tile_size][tile_size];
    
    float p_val = 0.0f;
    // Slide across channels into z directions
    for (int channel_id{}; channel_id < CHANNEL_COUNT; channel_id++)
    {
        // load tile into shared mem
        // each thread loads itself if inside board bounds, else 0
        if (valid)
        {
            tile_s[threadIdx.y][threadIdx.x] = I[board_offset + channel_offset + (y * board_width + x)];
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
                if (row + y < 0 || row + y >= board_height) { continue; }
                for (int col = -r; col <= r; col++)
                {
                    // skip columns to far out.
                    if (col + x < 0 || col + x >= board_width) { continue; }
                    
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
                        input_val = I[board_offset + channel_offset + ((y + row) * board_width + (x + col))];
                    }
        
                    p_val += input_val * body_filters[filter_id][channel_id][row + r][col + r]; 
                }
            }
        }
        __syncthreads();
        channel_offset += board_size;
    }

    if (valid)
    {
        P[(blockIdx.z * board_size) + (y * board_width + x)] = p_val;
    }
}


__global__ void BatchNorm(float* O, float* scale, float* shift, int batch_size)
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


// hadnles the calling of kerenls, loading weights for each block.
// Current block structure is conv3x3 -> bn -> relu -> conv3x3 -> bn -> conv1x1 -> shortcut -> relu
void ResidualBlock()
{
    // compute Bn1 stats

    // compute Bn2 stats

    // compute 
};









/*
NOTES 

can only paralize width wise not depth wise, each layer must be at occupancy.

RTX5090 ca
Constant cache per SM	8 KB
Constant memory address space	64 KB
Unified L1/shared memory per SM	128 KB
L2 cache (GPU-wide)	96 MB


Can probably load entire weights into memory at once, params is 267,731 * 4 or 1MEGA BYTE TOTAL so should be no problem. 


flow is like this for body.
want to do inference one layer at a time for now that is 16 input and 16 output channels.
at each point we can linearize the layer into -> BOARD_SIZE * BOARD_SIZE * OUTPUT_CHANNELS.
We can load all 16 channels into constantmemory  

*/
