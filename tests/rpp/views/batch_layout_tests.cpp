#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <tuple>
#include <type_traits>

#include <gtest/gtest.h>

#include <rpp/architecture.hpp>
#include <rpp/basis/basis_pack.hpp>
#include <rpp/views/batch.hpp>
#include <rpp/views/dense_tensor_view.hpp>

namespace {

TEST(BatchLayoutTests, TaggedTensorIndicesFollowArchitecture) {
    using Architecture = rpp::arch::Architecture32;
    using Index = Architecture::Index;
    using Basis = rpp::basis::TensorBasis<Architecture>;
    using View = rpp::DenseTensorView<Architecture::Ptr<int>, Basis>;
    using Batch = rpp::Batch<View>;

    static_assert(std::is_same_v<View::Index, Index>);
    static_assert(std::is_same_v<Batch::Index, Index>);

    const Index degree_begin[] = {0, 1, 3};
    const Basis basis{2, 1, degree_begin};
    const auto bases = rpp::basis::make_basis_pack(basis);
    int data[] = {1, 2, 3, 4, 5, 6};
    const Batch batch{data, {basis.size()}, {Basis::Tag{}, 0, 1}};

    const auto fragment = batch.view(bases, Index{1}).degree_view(1);
    static_assert(std::is_same_v<decltype(fragment.size()), Index>);
    EXPECT_EQ(fragment.size(), 2);
    EXPECT_EQ(fragment[0], 5);
    EXPECT_EQ(fragment[1], 6);
}

// Models iterator addition without forming a pointer into a large allocation.
struct PositionIterator {
    using iterator_category = std::random_access_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = int;
    using pointer = int*;
    using reference = int&;

    difference_type position;

    PositionIterator operator+(difference_type offset) const noexcept {
        return {position + offset};
    }
};

TEST(NoStrideLayoutTests, MapsTupleOfIterators) {
    constexpr PositionIterator first{17};
    constexpr PositionIterator second{29};
    const auto [mapped_first, mapped_second] =
        rpp::layouts::NoStrideLayout{}.map(std::make_tuple(first, second), 3);

    EXPECT_EQ(mapped_first.position, 20);
    EXPECT_EQ(mapped_second.position, 32);
}

constexpr std::int32_t batch_index = 65'536;
constexpr rpp::layouts::StrideLayout<std::int32_t> layout{65'536};
constexpr std::int64_t expected_offset = 4'294'967'296;

TEST(StrideLayoutTests, MapsIteratorWithOffsetBeyondInt32) {
    constexpr PositionIterator start{17};
    if (std::numeric_limits<std::ptrdiff_t>::max() <
        expected_offset + start.position) {
        GTEST_SKIP() << "The expected position must fit in std::ptrdiff_t";
    }

    const auto mapped = layout.map(start, batch_index);

    EXPECT_EQ(mapped.position, expected_offset + start.position);
}

TEST(StrideLayoutTests, MapsTupleOfIteratorsWithOffsetBeyondInt32) {
    constexpr PositionIterator first{17};
    constexpr PositionIterator second{29};
    if (std::numeric_limits<std::ptrdiff_t>::max() <
        expected_offset + second.position) {
        GTEST_SKIP() << "The expected positions must fit in std::ptrdiff_t";
    }

    const auto [mapped_first, mapped_second] =
        layout.map(std::make_tuple(first, second), batch_index);

    EXPECT_EQ(mapped_first.position, expected_offset + first.position);
    EXPECT_EQ(mapped_second.position, expected_offset + second.position);
}

} // namespace
