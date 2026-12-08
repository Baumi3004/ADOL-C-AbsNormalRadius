#ifdef ADOLC_SPARSE
#include <ColPack/ColPackHeaders.h>
#include <adolc/adalloc.h>
#include <adolc/sparse/sparsematrix.h>
#include <adolc/valuetape/sparseinfos.h>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
namespace ADOLC::Sparse {

template <>
void generateSeedJac<CompressionMode::Column>(int dimOut, int dimIn,
                                              const std::span<uint *> JP,
                                              double ***Seed, int *p) {
  int dummy = 0;
  ColPack::BipartiteGraphPartialColoringInterface(SRC_MEM_ADOLC, JP.data(),
                                                  dimOut, dimIn)
      .GenerateSeedJacobian_unmanaged(Seed, &dummy, p, "SMALLEST_LAST",
                                      "COLUMN_PARTIAL_DISTANCE_TWO");
}
template <>
void generateSeedJac<CompressionMode::Row>(int dimOut, int dimIn,
                                           const std::span<uint *> JP,
                                           double ***Seed, int *p) {
  int dummy = 0;
  ColPack::BipartiteGraphPartialColoringInterface(SRC_MEM_ADOLC, JP.data(),
                                                  dimOut, dimIn)
      .GenerateSeedJacobian_unmanaged(Seed, p, &dummy, "SMALLEST_LAST",
                                      "ROW_PARTIAL_DISTANCE_TWO");
}
struct SparseJacInfos::Impl {
  // unique ptr is used, because colpack does not specify copy assignment or
  // constructor...
  std::unique_ptr<ColPack::BipartiteGraphPartialColoringInterface> g_;
  ColPack::JacobianRecovery1D jr1d_{};

  Impl()
      : g_(std::make_unique<ColPack::BipartiteGraphPartialColoringInterface>(
            SRC_WAIT)) {}
};

SparseJacInfos::~SparseJacInfos() {

  for (auto &j : JP_) {
    delete[] j;
    j = nullptr;
  }
}

SparseJacInfos::SparseJacInfos()
    : pimpl_(std::make_unique<SparseJacInfos::Impl>()) {}

SparseJacInfos::SparseJacInfos(SparseJacInfos &&other) noexcept
    : pimpl_(std::move(other.pimpl_)), y_(std::move(other.y_)),
      Seed_(other.Seed_), B_(std::move(other.B_)), JP_(std::move(other.JP_)),
      depen_(other.depen_), nnzIn_(other.nnzIn_), seedClms_(other.seedClms_),
      seedRows_(other.seedRows_) {

  // Null out source object's pointers to prevent double deletion
  other.Seed_ = nullptr;
}

SparseJacInfos &SparseJacInfos::operator=(SparseJacInfos &&other) noexcept {
  if (this != &other) {
    // Free existing resources

    for (auto &jp : JP_) {
      delete[] jp;
      jp = nullptr;
    }

    // Move resources
    pimpl_ = std::move(other.pimpl_);
    y_ = std::move(other.y_);
    Seed_ = other.Seed_;
    B_ = std::move(other.B_);
    JP_ = std::move(other.JP_);
    depen_ = other.depen_;
    nnzIn_ = other.nnzIn_;
    seedClms_ = other.seedClms_;
    seedRows_ = other.seedRows_;

    // Null out moved-from object’s pointers
    other.Seed_ = nullptr;
    other.depen_ = 0;
    other.nnzIn_ = 0;
    other.seedClms_ = 0;
    other.seedRows_ = 0;
  }
  return *this;
}

void SparseJacInfos::initColoring(int dimOut, int dimIn) {
  pimpl_->g_ =
      std::make_unique<ColPack::BipartiteGraphPartialColoringInterface>(
          SRC_MEM_ADOLC, JP_.data(), dimOut, dimIn);
  pimpl_->jr1d_ = ColPack::JacobianRecovery1D();
}

void SparseJacInfos::generateSeedJac(const std::string &coloringVariant) {
  pimpl_->g_->GenerateSeedJacobian(&Seed_, &seedRows_, &seedClms_,
                                   "SMALLEST_LAST", coloringVariant);
}

void SparseJacInfos::generateSeedJacSerial(
    const std::string &coloringVariant) {
#ifdef _OPENMP
  const int numThreads = omp_get_max_threads();
  omp_set_num_threads(1);
#endif
  pimpl_->g_->GenerateSeedJacobian(&Seed_, &seedRows_, &seedClms_,
                                   "SMALLEST_LAST", coloringVariant);
#ifdef _OPENMP
  omp_set_num_threads(numThreads);
#endif
}

void SparseJacInfos::recoverRowFormatUserMem(SparseMatrix &sparseJac) const {
  using coordinate_type = CoordinateFormatTripled::coordinate_type;
  assert(pimpl_->g_.get() != nullptr);
  assert(sparseJac.size() == to_size_t(nnzIn_));

  // The following is ColPack's routine adapted to our CoordinateFormatTriplet
  // layout
  const auto rowCount =
      static_cast<coordinate_type>(pimpl_->g_->GetRowVertexCount());
  std::vector<int> vi_LeftVertexColors;
  pimpl_->g_->GetLeftVertexColors(vi_LeftVertexColors);

  size_t numOfNonZeros_count = 0;
  for (coordinate_type i = 0; i < rowCount; i++) {
    const size_t numOfNonZeros = JP_[i][0];
    for (size_t j = 1; j <= numOfNonZeros; j++) {
      sparseJac[numOfNonZeros_count] = {i, JP_[i][j],
                                        B_[vi_LeftVertexColors[i]][JP_[i][j]]};
      numOfNonZeros_count++;
    }
  }
}

void SparseJacInfos::recoverRowFormat(SparseMatrix &sparseJac) const {
  sparseJac.resize(nnzIn_);
  recoverRowFormatUserMem(sparseJac);
}

void SparseJacInfos::recoverColFormatUserMem(SparseMatrix &sparseJac) const {
  using coordinate_type = CoordinateFormatTripled::coordinate_type;
  assert(pimpl_->g_.get() != nullptr);
  assert(sparseJac.size() == to_size_t(nnzIn_));

  // The following is ColPack's routine adapted to our CoordinateFormatTriplet
  // layout
  const auto rowCount =
      static_cast<coordinate_type>(pimpl_->g_->GetRowVertexCount());
  std::vector<int> vi_RightVertexColors;
  pimpl_->g_->GetRightVertexColors(vi_RightVertexColors);

  size_t numOfNonZeros_count = 0;
  for (coordinate_type i = 0; i < rowCount; i++) {
    const size_t numOfNonZeros = JP_[i][0];
    for (size_t j = 1; j <= numOfNonZeros; j++) {
      sparseJac[numOfNonZeros_count] = {i, JP_[i][j],
                                        B_[i][vi_RightVertexColors[JP_[i][j]]]};
      numOfNonZeros_count++;
    }
  }
}

void SparseJacInfos::recoverColFormat(SparseMatrix &sparseJac) const {
  sparseJac.resize(nnzIn_);
  recoverColFormatUserMem(sparseJac);
}

namespace {
using detail::classifySparseANFBlock;
using detail::SparseANFBlock;
using Coordinates = CoordinateFormatTripled::Coordinates;
using coordinate_type = CoordinateFormatTripled::coordinate_type;

SparseShape countSparseANFEntries(const std::vector<uint *> &JP, int depen,
                                  int indep) {
  SparseShape counts;
  for (coordinate_type row = 0; row < JP.size(); ++row) {
    const auto numOfNonZeros = JP[row][0];
    for (unsigned int j = 1; j <= numOfNonZeros; ++j) {
      switch (classifySparseANFBlock(
          Coordinates{.rowIndex_ = row, .colIndex_ = JP[row][j]}, depen,
          indep)) {
      case SparseANFBlock::Y:
        ++counts.y;
        break;
      case SparseANFBlock::J:
        ++counts.j;
        break;
      case SparseANFBlock::Z:
        ++counts.z;
        break;
      case SparseANFBlock::L:
        ++counts.l;
        break;
      }
    }
  }
  return counts;
}

void fillSparseANF(const std::vector<uint *> JP, const double *const *B,
                   const std::vector<int> &leftVertexColors, int depen,
                   int indep, SparseANF &sparseANF) {

  SparseShape offsets;
  for (coordinate_type row = 0; row < JP.size(); ++row) {
    const auto numOfNonZeros = JP[row][0];
    for (unsigned int j = 1; j <= numOfNonZeros; ++j) {
      const auto col = JP[row][j];
      const auto value = B[leftVertexColors[row]][col];

      Coordinates coords{.rowIndex_ = row, .colIndex_ = col};
      switch (classifySparseANFBlock(coords, depen, indep)) {
      case SparseANFBlock::Y:
        sparseANF.Y[offsets.y++] = CoordinateFormatTripled(coords, value);
        break;
      case SparseANFBlock::J:
        coords = {coords.rowIndex_, coords.colIndex_ - indep};
        sparseANF.J[offsets.j++] = CoordinateFormatTripled(coords, value);
        break;
      case SparseANFBlock::Z:
        coords = {coords.rowIndex_ - depen, col};
        sparseANF.Z[offsets.z++] = CoordinateFormatTripled(coords, value);
        break;
      case SparseANFBlock::L:
        coords = {coords.rowIndex_ - depen, coords.colIndex_ - indep};
        sparseANF.L[offsets.l++] = CoordinateFormatTripled(coords, value);
        break;
      }
    }
  }
}
} // namespace

/**
 * @brief Split the recovered extended Jacobian into caller-provided ANF blocks.
 *
 * @note The recovery loop is based on the same ColPack data used by
 *       `recoverRowFormatUserMem`, but partitions the extended Jacobian into
 *       block-local `Y`, `J`, `Z`, and `L` sparse matrices.
 */
void SparseJacInfos::recoverANFUserMem(SparseANF &sparseANF, int indep,
                                       int numSwitches) const {
  assert(pimpl_->g_.get() != nullptr);
  const int depen = depen_ - numSwitches;
  assert(depen > 0);

  std::vector<int> leftVertexColors;
  pimpl_->g_->GetLeftVertexColors(leftVertexColors);
  fillSparseANF(JP_, B_.data(), leftVertexColors, depen, indep, sparseANF);
}

/**
 * @brief Split the recovered extended Jacobian into the four ANF blocks.
 *
 * @note The recovered entries are partitioned according to the abs-normal
 *       block structure `[Y J; Z L]`, with rows ordered as `[y ; z]` and
 *       columns ordered as `[x ; |z|]`. Entries inside the returned blocks
 *       use block-local coordinates.
 */
void SparseJacInfos::recoverANF(SparseANF &sparseANF, int indep,
                                int numSwitches) const {
  assert(pimpl_->g_.get() != nullptr);
  const int depen = depen_ - numSwitches;
  assert(depen >= 0);
  sparseANF.resize(countSparseANFEntries(JP_, depen, indep));
  recoverANFUserMem(sparseANF, indep, numSwitches);
}

ReducedPattern SparseJacInfos::reducedPattern(
    const std::vector<bool> &isAlmostActive, size_t depen, size_t indep,
    size_t numSwitches) const {
  if (isAlmostActive.size() != numSwitches)
    throw std::invalid_argument(
        "reducedPattern: active mask size does not match numSwitches");
  if (JP_.size() != depen + numSwitches)
    throw std::invalid_argument(
        "reducedPattern: cached pattern size does not match dimensions");

  ReducedPattern pattern;
  pattern.activeMap.assign(numSwitches, -1);
  size_t numActive = 0;
  for (size_t j = 0; j < numSwitches; ++j) {
    if (isAlmostActive[j])
      pattern.activeMap[j] = static_cast<int>(numActive++);
  }

  using BitWord = std::uint64_t;
  constexpr size_t bitsPerWord = 64;
  const size_t totalCols = indep + numSwitches;
  const size_t words = (totalCols + bitsPerWord - 1) / bitsPerWord;

  auto setBit = [](std::vector<BitWord> &bits, size_t bit) {
    bits[bit / bitsPerWord] |= BitWord{1} << (bit % bitsPerWord);
  };

  // valueSupport[j] structurally describes |z_j| in terms of reduced sources.
  // It contains x indices and active switch indices only. Active switches are
  // represented by their new source column indep+j until remapping at output.
  std::vector<std::vector<BitWord>> valueSupport(numSwitches);
  std::vector<BitWord> scratch;

  auto expandRow = [&](const uint *row, size_t switchLimit,
                       std::vector<BitWord> &out) {
    out.assign(words, 0);
    for (uint p = 1; p <= row[0]; ++p) {
      const size_t col = row[p];
      if (col < indep) {
        setBit(out, col);
      } else {
        const size_t switchIdx = col - indep;
        // L is lower triangular, so switch rows only depend on earlier
        // switches. Forward/self references are invalid and ignored.
        if (switchIdx < switchLimit) {
          const auto &support = valueSupport[switchIdx];
          for (size_t w = 0; w < words; ++w)
            out[w] |= support[w];
        }
      }
    }
  };

  for (size_t j = 0; j < numSwitches; ++j) {
    expandRow(JP_[depen + j], j, scratch);
    if (isAlmostActive[j]) {
      valueSupport[j].assign(words, 0);
      setBit(valueSupport[j], indep + j);
    } else {
      valueSupport[j] = std::move(scratch);
    }
  }

  pattern.rowptr.push_back(0);
  auto emitRow = [&](const std::vector<BitWord> &bits, size_t reducedRow) {
    for (size_t w = 0; w < words; ++w) {
      BitWord word = bits[w];
      for (size_t b = 0; b < bitsPerWord; ++b) {
        if ((word & (BitWord{1} << b)) == 0)
          continue;
        const size_t fullCol = w * bitsPerWord + b;
        size_t reducedCol = 0;
        if (fullCol < indep) {
          reducedCol = fullCol;
        } else {
          const int compact = pattern.activeMap[fullCol - indep];
          if (compact < 0)
            continue;
          reducedCol = indep + static_cast<size_t>(compact);
        }
        pattern.colidx.push_back(static_cast<uint>(reducedCol));

        const bool dependentRow = reducedRow < depen;
        const bool independentCol = reducedCol < indep;
        if (dependentRow && independentCol)
          ++pattern.counts.y;
        else if (dependentRow)
          ++pattern.counts.j;
        else if (independentCol)
          ++pattern.counts.z;
        else
          ++pattern.counts.l;
      }
    }
    pattern.rowptr.push_back(static_cast<uint>(pattern.colidx.size()));
  };

  // Rows [y ; z_active], active switches in ascending full-switch order.
  for (size_t r = 0; r < depen; ++r) {
    expandRow(JP_[r], numSwitches, scratch);
    emitRow(scratch, r);
  }
  for (size_t j = 0; j < numSwitches; ++j) {
    if (!isAlmostActive[j])
      continue;
    expandRow(JP_[depen + j], j, scratch);
    emitRow(scratch, depen + static_cast<size_t>(pattern.activeMap[j]));
  }

  return pattern;
}

void generateSeedHess(int dimIn, const std::span<uint *> HP, double ***Seed,
                      int *p, const std::string &coloringVariant) {
  int seed_rows = 0;
  ColPack::GraphColoringInterface(SRC_MEM_ADOLC, HP.data(), dimIn)
      .GenerateSeedHessian_unmanaged(Seed, &seed_rows, p, "SMALLEST_LAST",
                                     coloringVariant);
}

struct SparseHessInfos::Impl {
  // unique ptr is used, because colpack does not specify copy assignment or
  // constructor...
  std::unique_ptr<ColPack::GraphColoringInterface> g_;
  ColPack::HessianRecovery hr_;

  Impl() : g_(std::make_unique<ColPack::GraphColoringInterface>(SRC_WAIT)) {}
};

SparseHessInfos::~SparseHessInfos() {
  for (auto &h : HP_) {
    delete[] h;
    h = nullptr;
  }
}

SparseHessInfos::SparseHessInfos()
    : pimpl_(std::make_unique<SparseHessInfos::Impl>()) {};

SparseHessInfos::SparseHessInfos(SparseHessInfos &&other) noexcept
    : pimpl_(std::move(other.pimpl_)), Hcomp_(std::move(other.Hcomp_)),
      Xppp_(std::move(other.Xppp_)), Yppp_(std::move(other.Yppp_)),
      Zppp_(std::move(other.Zppp_)), Upp_(std::move(other.Upp_)),
      HP_(std::move(other.HP_)), nnzIn_(other.nnzIn_), indep_(other.indep_),
      p_(other.p_) {
  // Null out moved-from object's pointers
}

SparseHessInfos &SparseHessInfos::operator=(SparseHessInfos &&other) noexcept {
  if (this != &other) {
    // Free existing resources

    for (auto &hp : HP_) {
      delete[] hp;
      hp = nullptr;
    }

    // Move resources
    pimpl_ = std::move(other.pimpl_);
    Hcomp_ = std::move(other.Hcomp_);
    Xppp_ = std::move(other.Xppp_);
    Yppp_ = std::move(other.Yppp_);
    Zppp_ = std::move(other.Zppp_);
    Upp_ = std::move(other.Upp_);
    HP_ = std::move(other.HP_);
    nnzIn_ = other.nnzIn_;
    indep_ = other.indep_;
    p_ = other.p_;

    // Null out moved-from object's pointers
    other.nnzIn_ = 0;
    other.indep_ = 0;
    other.p_ = 0;
  }
  return *this;
}

void SparseHessInfos::initColoring(int dimIn) {
  pimpl_->g_ = std::make_unique<ColPack::GraphColoringInterface>(
      SRC_MEM_ADOLC, HP_.data(), dimIn);
  pimpl_->hr_ = ColPack::HessianRecovery();
}

void SparseHessInfos::generateSeedHess(double ***Seed,
                                       const std::string &coloringVariant) {
  int dummy = 0;
  pimpl_->g_->GenerateSeedHessian(Seed, &dummy, &p_, "SMALLEST_LAST",
                                  coloringVariant);
}

void SparseHessInfos::indirectRecoverUserMem(unsigned int **rind,
                                             unsigned int **cind,
                                             double **values) {
  pimpl_->hr_.IndirectRecover_CoordinateFormat_usermem(
      pimpl_->g_.get(), Hcomp_.data(), HP_.data(), rind, cind, values);
}

void SparseHessInfos::directRecoverUserMem(unsigned int **rind,
                                           unsigned int **cind,
                                           double **values) {
  pimpl_->hr_.DirectRecover_CoordinateFormat_usermem(
      pimpl_->g_.get(), Hcomp_.data(), HP_.data(), rind, cind, values);
}

void SparseHessInfos::indirectRecover(unsigned int **rind, unsigned int **cind,
                                      double **values) {
  pimpl_->hr_.IndirectRecover_CoordinateFormat_unmanaged(
      pimpl_->g_.get(), Hcomp_.data(), HP_.data(), rind, cind, values);
}

void SparseHessInfos::directRecover(unsigned int **rind, unsigned int **cind,
                                    double **values) {
  pimpl_->hr_.DirectRecover_CoordinateFormat_unmanaged(
      pimpl_->g_.get(), Hcomp_.data(), HP_.data(), rind, cind, values);
}

} // namespace ADOLC::Sparse
#endif // ADOLC_SPARSE
