




constexpr int KERNEL_SIZE = 3;

__constant__ float kernel[KERNEL_SIZE][KERNEL_SIZE];


// load tile into shared, halo cells cached
template<int tile_size>
__global__ void ConvFilter(float* I, float* P, int r, int height, int width)
{   
    // load tile into shared mem
    __shared__ float tile_s[tile_size][tile_size];

    // global variables, in the matrix
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int y = blockDim.y * blockIdx.y + threadIdx.y;
   
    if (y < height && x < width)
    {
        tile_s[threadIdx.y][threadIdx.x] = I[y * width + x];
    }
    else
    {
       tile_s[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();
    
    if (x >= width || y >= height)
        return;

    float p_val = 0.0f;

    for (int row = -r;  row <= r; row++)
    {
        if (row + y < 0 || row + y >= height) { continue; }
        for (int col = -r; col <= r; col++)
        {
            if (col + x < 0 || col + x >= width) { continue; }
            
            float input_val;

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
                input_val = I[(y + row) * width + (x + col)];
            }

            p_val += kernel[row + r][col + r] * input_val;
        }  
    }

    P[y * width + x] = p_val;
}







