#include <cuda_runtime.h>
#include <memory>
#include <array>
#include <utility>

#include "global.hpp"
#include "loader.hpp"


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

    Network& operator=(Network&& other) noexcept
    {
        std::swap(weights_d_, other.weights_d_);
        std::swap(buffer_a_, other.buffer_a_);
        std::swap(buffer_b_, other.buffer_b_);
        std::swap(buffer_c_, other.buffer_c_);
        std::swap(sections_, other.sections_);
        std::swap(value_output_, other.value_output_);
        std::swap(policy_output_, other.policy_output_);

        return *this;
    }

    Network(Network&& other) noexcept
        : weights_d_(std::exchange(other.weights_d_, nullptr)),
        sections_(std::move(other.sections_)),
        buffer_a_(std::exchange(other.buffer_a_, nullptr)),
        buffer_b_(std::exchange(other.buffer_b_, nullptr)),
        buffer_c_(std::exchange(other.buffer_c_, nullptr)),
        value_output_(std::move(other.value_output_)),
        policy_output_(std::move(other.policy_output_))
    { }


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
