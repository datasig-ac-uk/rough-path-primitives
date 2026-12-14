#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <tuple>

#include <gtest/gtest.h>

#include <rpp/views/batch.hpp>

namespace {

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
