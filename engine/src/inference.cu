#include "inference.cuh"
#include "global.hpp"
#include <algorithm>

// TODO: BATCH SIZE Is passed as param in alot of kernels, when its already a global constexpr.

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

template<int tile_size, int r, int in_channels = CHANNEL_COUNT, int out_channels = CHANNEL_COUNT>
__global__ void ConvLayer(float* I, float* P, const float* body_filters)
{  
    // global variables
    constexpr int kernel_width = 2 * r + 1;
    const int board_area = BOARD_SIZE * BOARD_SIZE;
    const int y = blockDim.y * blockIdx.y + threadIdx.y;
    const int x = blockDim.x * blockIdx.x + threadIdx.x;
    const int board_id = blockIdx.z / out_channels;
    const int filter_id = blockIdx.z % out_channels;

    int channel_offset = 0; 
    const int board_offset = board_id * in_channels * board_area;  

    const bool valid = x < BOARD_SIZE && y < BOARD_SIZE;
   
    __shared__ float tile_s[tile_size][tile_size];
    
    float p_val = 0.0f;
    // Slide across channels into z directions
    for (int channel_id{}; channel_id < in_channels; channel_id++)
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
                    
                    const int filter_offset = ((filter_id * in_channels + channel_id) * kernel_width + (row + r)) * kernel_width + (col + r);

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

template<int channels = CHANNEL_COUNT>
__global__ void BatchNorm(float* O, const float* scale, const float* shift, int batch_size)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;      
    int z = blockDim.z * blockIdx.z + threadIdx.z;
    int o_channel = z % channels;

    if (x >= BOARD_SIZE || y >= BOARD_SIZE || z >= batch_size * channels)
    {
        return;
    }

    O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x] = (O[(z * BOARD_SIZE * BOARD_SIZE) + (y * BOARD_SIZE) + x]) * scale[o_channel] + shift[o_channel];
}

__global__ void ReLU(float* O)
{
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;      
    int z = blockDim.z * blockIdx.z + threadIdx.z;

    if (x >= BOARD_SIZE || y >= BOARD_SIZE)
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

// j = BATCH_SIZE
// k = input features
// l = output logits
template<int tile_size, int j, int k, int l>
__global__ void MatMulHead(const float* M, const float* N, float* P, const float* bias)
{
    __shared__ float M_shared[tile_size][tile_size];
    __shared__ float N_shared[tile_size][tile_size];

    const int colStart = blockDim.x * blockIdx.x * COARSE_FACTOR + threadIdx.x;
    const int row = blockDim.y * blockIdx.y + threadIdx.y;

    float P_accum[COARSE_FACTOR]{};

    for (int phase{}; phase < (k + tile_size - 1) / tile_size; phase++)
    {
        // Load input features
        if (row < j && phase * tile_size + threadIdx.x < k)
        {
            M_shared[threadIdx.y][threadIdx.x] = M[row * k + phase * tile_size + threadIdx.x];
        }
        else
        {
            M_shared[threadIdx.y][threadIdx.x] = 0.0f;
        }

        for (int c = 0; c < COARSE_FACTOR; ++c)
        {
            const int col = colStart + c * tile_size;

            // PyTorch stores linear weights as [outputs][inputs]
            if (col < l && phase * tile_size + threadIdx.y < k)
            {
                N_shared[threadIdx.y][threadIdx.x] = N[col * k + phase * tile_size + threadIdx.y];
            }
            else
            {
                N_shared[threadIdx.y][threadIdx.x] = 0.0f;
            }

            __syncthreads();

            for (int i{}; i < tile_size; i++)
            {
                P_accum[c] += M_shared[threadIdx.y][i] * N_shared[i][threadIdx.x];
            }

            __syncthreads();
        }
    }

    for (int c = 0; c < COARSE_FACTOR; ++c)
    {
        const int col = colStart + c * tile_size;

        if (row < j && col < l)
        {
            P[row * l + col] = P_accum[c] + bias[col];
        }
    }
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
    const float* weight_ptr = weights_d_ + sections_[GONN::BODY].offset / sizeof(float) + (layer * block_weights);

    constexpr int grid_dim = (BOARD_SIZE + TILE_SIZE - 1) / TILE_SIZE;

    dim3 grid_size(grid_dim, grid_dim, BATCH_SIZE * CHANNEL_COUNT);
    dim3 block_size(TILE_SIZE, TILE_SIZE, 1);

    // compute Conv 1
    ConvLayer<TILE_SIZE, KERNEL_SIZE / 2><<<grid_size, block_size>>>(buffer_a_, buffer_b_, weight_ptr);
    weight_ptr += conv_size;

    BatchNorm<<<grid_size, block_size>>>(buffer_b_, weight_ptr, weight_ptr + CHANNEL_COUNT, BATCH_SIZE);
    weight_ptr += bn_size;

    ReLU<<<grid_size, block_size>>>(buffer_b_);


    // compute Conv 2
    ConvLayer<TILE_SIZE, KERNEL_SIZE / 2><<<grid_size, block_size>>>(buffer_b_, buffer_c_, weight_ptr);
    weight_ptr += conv_size;

    BatchNorm<<<grid_size, block_size>>>(buffer_c_, weight_ptr, weight_ptr + CHANNEL_COUNT, BATCH_SIZE);
    weight_ptr += bn_size;

    // Conv 1x1 Shortcut and relu
    ConvLayer<TILE_SIZE, 0><<<grid_size, block_size>>>(buffer_c_, buffer_b_, weight_ptr);

    ShortcutAdd<<<grid_size, block_size>>>(buffer_b_, buffer_a_, BATCH_SIZE);
    ReLU<<<grid_size, block_size>>>(buffer_a_);
};


// input channels only 2, 
void Network::ForwardStem()
{
    // batch a should already be loaded with the weights.
    constexpr int grid_dim = (BOARD_SIZE + TILE_SIZE - 1) / TILE_SIZE;
    const float* weight_ptr = weights_d_ + sections_[GONN::STEM].offset / sizeof(float);
    dim3 grid_size(grid_dim, grid_dim, BATCH_SIZE * CHANNEL_COUNT);
    dim3 block_size(TILE_SIZE, TILE_SIZE, 1);

    ConvLayer<TILE_SIZE, STEM_KERNEL_SIZE / 2, INPUT_CHANNELS, CHANNEL_COUNT><<<grid_size, block_size>>>(buffer_a_, buffer_b_, weight_ptr);
    // only need to move input channel count
    weight_ptr += CHANNEL_COUNT * INPUT_CHANNELS * STEM_KERNEL_SIZE * STEM_KERNEL_SIZE;

    BatchNorm<<<grid_size, block_size>>>(buffer_b_, weight_ptr, weight_ptr + CHANNEL_COUNT, BATCH_SIZE);
    ReLU<<<grid_size, block_size>>>(buffer_b_);
}


// basically a reduction add of e^val then returne e^val / 
// at max we would have 16*16 vaues so no need for blocking/tiling. each block will handle 1 board.
// 1 block per x direction
// each board is in y direction
__global__ void Softmax(float* I, int batch_size)
{
    constexpr int logits_length = BOARD_SIZE * BOARD_SIZE + 1;
    __shared__ float logits[logits_length];
    __shared__ float logits_red[logits_length];

    const int x = threadIdx.x;
    const int y = (blockDim.y * blockIdx.y) + threadIdx.y;

    // load logits into shared
    if (x < logits_length && y < batch_size)
    {
        logits[x] = expf(I[(y * logits_length) + x] / TEMP);
        logits_red[x] = logits[x];
    }

    for (int stride{1 << (31 - __clz(logits_length))}; stride >= 1; stride /= 2)
    {
        __syncthreads();
        if (x < stride && x + stride < logits_length)
        {
            logits_red[x] += logits_red[x + stride];
        }
    }

    __syncthreads();

    if (x < logits_length && y < batch_size)
    {
        I[(y * logits_length) + x] = logits[x] / logits_red[0];
    }
}

void Network::ForwardPolicyHead()
{
    constexpr int policy_channels = 2;
    constexpr int policy_bn_size = 2 * policy_channels;

    constexpr int grid_dim = (BOARD_SIZE + TILE_SIZE - 1) / TILE_SIZE;
    const float* weight_ptr = weights_d_ + sections_[GONN::POLICY_HEAD].offset / sizeof(float);

    dim3 grid_size(grid_dim, grid_dim, BATCH_SIZE * 2);
    dim3 block_size(TILE_SIZE, TILE_SIZE, 1);

    // 1x1 kernel for all channels output is 2 channels per board, so board_size * board_size * 2 weights. = 9x9*2 = 162 weights per board
    ConvLayer<TILE_SIZE, 0, CHANNEL_COUNT, 2><<<grid_size, block_size>>>(buffer_a_, buffer_b_, weight_ptr);
    weight_ptr += CHANNEL_COUNT * 2;
    BatchNorm<2><<<grid_size, block_size>>>(buffer_b_, weight_ptr, weight_ptr + policy_channels, BATCH_SIZE);
    weight_ptr += policy_bn_size;
    
    ReLU<<<grid_size, block_size>>>(buffer_b_);


    // treat kernel now as flattened. [batch_id][162 weights];
    // Fully connected layer
    constexpr int inputs = 2 * BOARD_SIZE * BOARD_SIZE;
    constexpr int outputs = BOARD_SIZE * BOARD_SIZE + 1;
    constexpr int matmul_tile = 16;

    dim3 matmul_block(matmul_tile, matmul_tile);
    dim3 matmul_grid((outputs + matmul_tile * COARSE_FACTOR - 1) / (matmul_tile * COARSE_FACTOR), (BATCH_SIZE + matmul_tile - 1) / matmul_tile);

    MatMulHead<matmul_tile, BATCH_SIZE, inputs, outputs><<<matmul_grid, matmul_block>>>(buffer_b_, weight_ptr, buffer_c_, weight_ptr + inputs * outputs);

    dim3 soft_grid(1, BATCH_SIZE);
    dim3 soft_block((BOARD_SIZE * BOARD_SIZE) + 1);
    Softmax<<<soft_grid, soft_block>>>(buffer_c_, BATCH_SIZE);
}


template<int input_length, int BLOCK_DIM>
__global__ void DotProdReduction(const float* I, float* P, const float* weights)
{
    __shared__ float partial[BLOCK_DIM];

    const int segment = 2 * BLOCK_DIM * blockIdx.x;
    const int i = segment + threadIdx.x;
    const int board_offset = blockIdx.y * input_length;

    float dot_product = 0.0f;

    if (i < input_length)
    {
        dot_product = I[board_offset + i] * weights[i];
    }

    if (i + BLOCK_DIM < input_length)
    {
        dot_product += I[board_offset + i + BLOCK_DIM] * weights[i + BLOCK_DIM];
    }

    partial[threadIdx.x] = dot_product;
    __syncthreads();

    for (int stride = BLOCK_DIM / 2; stride >= 1; stride /= 2)
    {
        if (threadIdx.x < stride)
        {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }

        __syncthreads();
    }

    // Store partial sum for each block
    if (threadIdx.x == 0)
    {
        P[blockIdx.x * BATCH_SIZE + blockIdx.y] = partial[0];
    }
}

// Collect partial sums and add bias
__global__ void ValueBiasAdd(float* I, const float* bias, int segments)
{
    const int x = blockDim.x * blockIdx.x + threadIdx.x;

    if (x >= BATCH_SIZE) { return; }

    float sum = 0.0f;

    for (int i = 0; i < segments; i++)
    {
        sum += I[i * BATCH_SIZE + x];
    }

    I[x] = sum + *bias;
}

void Network::ForwardValueHead()
{
    // [BATCH][CHANNEL_COUNT][BOARD_SIZE][BOARD_SIZE] = [BATCH][1296]
    const float* weight_ptr = weights_d_ + sections_[GONN::VALUE_HEAD].offset / sizeof(float);

    constexpr int inputs = CHANNEL_COUNT * BOARD_SIZE * BOARD_SIZE;
    constexpr int block_dim = 256;
    constexpr int grid_dim = (inputs + 2 * block_dim - 1) / (2 * block_dim);

    dim3 grid_size(grid_dim, BATCH_SIZE, 1);
    dim3 block_size(block_dim, 1, 1);

    // First stage reduction
    DotProdReduction<inputs, block_dim><<<grid_size, block_size>>>(buffer_a_, buffer_b_, weight_ptr);

    weight_ptr += inputs;

    // Second stage reduction and bias
    ValueBiasAdd<<<(BATCH_SIZE + block_dim - 1) / block_dim, block_dim>>>(buffer_b_, weight_ptr, grid_dim);
}


void Network::Forward(const float* batch_ptr)
{
    constexpr int input_size = BATCH_SIZE * INPUT_CHANNELS * BOARD_SIZE * BOARD_SIZE * sizeof(float);

    cudaMemcpy(buffer_a_, batch_ptr, input_size, cudaMemcpyHostToDevice);
    
    ForwardStem();
    std::swap(buffer_a_, buffer_b_);
    
    // output is in buffer_a_.
    for (int layer{}; layer < NN_DEPTH; ++layer)
    {
        ResidualBlock(layer);
    }

    ForwardValueHead(); // output buffer_b_
    cudaMemcpy(value_output_.data(), buffer_b_, BATCH_SIZE * sizeof(float), cudaMemcpyDeviceToHost);
    ForwardPolicyHead(); // output buffer_c_ 
    cudaMemcpy(policy_output_.data(), buffer_c_, BATCH_SIZE * (BOARD_SIZE * BOARD_SIZE + 1) * sizeof(float), cudaMemcpyDeviceToHost);
    
};




