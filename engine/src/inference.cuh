#include "global.hpp"
#include "loader.hpp"
#include "memory"
#include "array"


class Network
{
private:
    float* weights_d_ = nullptr;
    GONN::SectionTable sections_;

    float* buffer_a_;
    float* buffer_b_;
    float* buffer_c_;
    
    void ResidualBlock(int layer);
    void ForwardStem();
    void ForwardPolicyHead();
    void ForwardValueHead();
    
public:
    std::array<float, BATCH_SIZE> value_output_{};
    std::array<float, BATCH_SIZE * (BOARD_SIZE * BOARD_SIZE + 1)> policy_output_{};

    Network(const GONN::SectionTable& sections, const std::unique_ptr<float[]>& weights_h, size_t total_bytes) 
    : sections_(sections)
    {
        const auto base_offset = sections_[GONN::STEM].offset;

        for (auto& section : sections_)
        {
            section.offset -= base_offset;
        }

        cudaMalloc(&weights_d_, total_bytes);
        cudaMemcpy(weights_d_, weights_h.get(), total_bytes, cudaMemcpyHostToDevice);

        // Allocate space for the buffers.
        constexpr int buffer_size = BATCH_SIZE * CHANNEL_COUNT * BOARD_SIZE * BOARD_SIZE * sizeof(float);
        cudaMalloc(&buffer_a_, buffer_size);
        cudaMalloc(&buffer_b_, buffer_size);
        cudaMalloc(&buffer_c_, buffer_size);
    }

    ~Network()
    {
        cudaFree(weights_d_);
        cudaFree(buffer_a_);
        cudaFree(buffer_b_);
        cudaFree(buffer_c_);
    }

    Network(const Network&) = delete;
    Network& operator=(const Network&) = delete;

    void Forward(const float* batch_ptr);
    void PrintLatestForward();
};

// Factory method for network.
std::optional<Network> NetworkFactory(const std::string& input_path);
