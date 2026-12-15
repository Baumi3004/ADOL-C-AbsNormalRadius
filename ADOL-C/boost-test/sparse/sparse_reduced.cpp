#define BOOST_TEST_DYN_LINK
#include "../const.h"

#include "adolc/sparse/sparsedrivers.h"
#include <adolc/adolc.h>
#include <adolc/drivers/absnormalform.h>
#include <adolc/drivers/psdrivers.h>
#include <boost/test/unit_test.hpp>
#include <cmath>
#include <span>
#include <vector>

namespace tt = boost::test_tools;

BOOST_AUTO_TEST_SUITE(test_sparse_reduced_abs_normal)

static_assert(
    ADOLC::AbsNormalFormType<ADOLC::Sparse::ReducedSparseANF>);

namespace {

constexpr int dimIn = 2;
constexpr int dimOut = 2;

std::vector<double> densify(const ADOLC::Sparse::SparseMatrix &matrix,
                            size_t rows, size_t cols) {
  std::vector<double> out(rows * cols, 0.0);
  for (size_t i = 0; i < matrix.size(); ++i)
    out[static_cast<size_t>(matrix.rowIndex(i)) * cols + matrix.colIndex(i)] =
        matrix.value(i);
  return out;
}

std::vector<double> densify(double *const *rows, size_t nrows,
                            size_t ncols) {
  std::vector<double> out(nrows * ncols, 0.0);
  for (size_t i = 0; i < nrows; ++i)
    for (size_t j = 0; j < ncols; ++j)
      out[i * ncols + j] = rows[i][j];
  return out;
}

void checkVector(const char *name, const std::vector<double> &actual,
                 const std::vector<double> &expected) {
  BOOST_TEST_CONTEXT(name) {
    BOOST_TEST_REQUIRE(actual.size() == expected.size());
    for (size_t i = 0; i < actual.size(); ++i)
      BOOST_TEST(actual[i] == expected[i], tt::tolerance(1e-12));
  }
}

void checkReducedAgainstDense(
    const ADOLC::Sparse::ReducedSparseANF &sparse,
    const ADOLC::ReducedAbsNormalForm &dense) {
  const auto sd = sparse.dims();
  const auto dd = dense.dims();

  BOOST_TEST(sd.m == dd.m);
  BOOST_TEST(sd.n == dd.n);
  BOOST_TEST(sd.s == dd.s);
  BOOST_TEST(sd.s_full == dd.s_full);

  checkVector("Y", densify(sparse.Y, sd.m, sd.n),
              densify(dense.Y.data(), dd.m, dd.n));
  checkVector("J", densify(sparse.J, sd.m, sd.s),
              densify(dense.J.data(), dd.m, dd.s));
  checkVector("Z", densify(sparse.Z, sd.s, sd.n),
              densify(dense.Z.data(), dd.s, dd.n));
  checkVector("L", densify(sparse.L, sd.s, sd.s),
              densify(dense.L.data(), dd.s, dd.s));
  checkVector("y", sparse.y, dense.y);
  checkVector("z", sparse.z, dense.z);
  checkVector("cy", sparse.cy, dense.cy);
  checkVector("cz", sparse.cz, dense.cz);
  checkVector("z_full", sparse.z_full, dense.z_full);
}

void checkReducedAgainstFull(
    const ADOLC::Sparse::ReducedSparseANF &reduced,
    const ADOLC::Sparse::SparseANF &full, size_t numSwitches) {
  checkVector("Y", densify(reduced.Y, dimOut, dimIn),
              densify(full.Y, dimOut, dimIn));
  checkVector("J", densify(reduced.J, dimOut, numSwitches),
              densify(full.J, dimOut, numSwitches));
  checkVector("Z", densify(reduced.Z, numSwitches, dimIn),
              densify(full.Z, numSwitches, dimIn));
  checkVector("L", densify(reduced.L, numSwitches, numSwitches),
              densify(full.L, numSwitches, numSwitches));
  checkVector("y", reduced.y, full.y);
  checkVector("z", reduced.z, full.z);
}

short tapeNestedProblem() {
  const short tag = createNewTape();
  setCurrentTape(tag);
  currentTape().enableMinMaxUsingAbs();
  trace_on(tag);
  {
    const double in[dimIn] = {0.7, -0.3};
    adouble x[dimIn];
    x[0] <<= in[0];
    x[1] <<= in[1];
    adouble z0 = fabs(x[1]);
    adouble z1 = fabs(x[0] + z0);
    adouble y0 = x[0] + z1;
    adouble y1 = x[1] - z0;
    double out0, out1;
    y0 >>= out0;
    y1 >>= out1;
  }
  trace_off();
  return tag;
}

} // namespace

BOOST_AUTO_TEST_CASE(ReducedSparseANFMatchesFullWhenAllActive) {
  const short tag = tapeNestedProblem();
  const double x[dimIn] = {0.7, -0.3};
  const int numSwitches = static_cast<int>(get_num_switches(tag));
  BOOST_TEST_REQUIRE(numSwitches == 2);

  ADOLC::Sparse::SparseANF full;
  BOOST_TEST_REQUIRE(
      ADOLC::Sparse::sparse_jac(tag, dimOut, dimIn, numSwitches, 0, x, full) >=
      0);

  ADOLC::Sparse::ReducedSparseANF reduced;
  const std::vector<bool> allActive(numSwitches, true);
  BOOST_TEST_REQUIRE(ADOLC::Sparse::sparse_jac_reduced(
                         tag, dimOut, dimIn, numSwitches, 1, x, reduced,
                         allActive) >= 0);

  checkReducedAgainstFull(reduced, full, static_cast<size_t>(numSwitches));
}

BOOST_AUTO_TEST_CASE(ReducedSparseANFMatchesDenseForMasks) {
  const short tag = tapeNestedProblem();
  const double x[dimIn] = {0.7, -0.3};
  const int numSwitches = static_cast<int>(get_num_switches(tag));
  BOOST_TEST_REQUIRE(numSwitches == 2);

  ADOLC::Sparse::SparseANF full;
  BOOST_TEST_REQUIRE(
      ADOLC::Sparse::sparse_jac(tag, dimOut, dimIn, numSwitches, 0, x, full) >=
      0);

  const std::vector<std::vector<bool>> masks = {
      {false, true}, {true, false}, {false, false}};
  for (const auto &mask : masks) {
    std::vector<double> xValues{0.7, -0.3};
    ADOLC::ReducedAbsNormalForm dense =
        ADOLC::ReducedAbsNormalForm::fromTape(tag);
    auto callback = [&mask](std::span<const double>, std::span<const double>, std::span<const double>) {
      return mask;
    };
    BOOST_TEST_REQUIRE(ADOLC::abs_normal_reduced(
                           tag, std::span<double>(xValues), dense, callback) >=
                       0);

    ADOLC::Sparse::ReducedSparseANF reduced;
    BOOST_TEST_REQUIRE(ADOLC::Sparse::sparse_jac_reduced(
                           tag, dimOut, dimIn, numSwitches, 1, x, reduced,
                           mask) >= 0);

    checkReducedAgainstDense(reduced, dense);
  }
}

BOOST_AUTO_TEST_SUITE_END()
