/**
 * @file nsga2_test.cpp
 * @author Sayan Goswami
 * @author Nanubala Gnana Sai
 *
 * ensmallen is free software; you may redistribute it and/or modify it under
 * the terms of the 3-clause BSD license.  You should have received a copy of
 * the 3-clause BSD license along with ensmallen.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#if defined(ENS_USE_COOT)
  #include <armadillo>
  #include <bandicoot>
#endif
#include <ensmallen.hpp>
#include "catch.hpp"
#include "test_function_tools.hpp"
#include "test_types.hpp"

using namespace ens;
using namespace ens::test;
using namespace std;

/**
 * Checks if low <= value <= high. Used by NSGA2FonsecaFlemingTest.
 *
 * @param value The value being checked.
 * @param low The lower bound.
 * @param high The upper bound.
 * @tparam The type of elements in the population set.
 * @return true if value lies in the range [low, high].
 * @return false if value does not lie in the range [low, high].
 */
template<typename ElemType>
bool IsInBounds(
    const ElemType& value, const ElemType& low, const ElemType& high)
{
  ElemType roundoff = ElemType(0.1);
  return !(value < (low - roundoff)) && !((high + roundoff) < value);
}

TEMPLATE_TEST_CASE("NSGA2_SchafferFunctionN1ElemTypeBounds", "[NSGA2]",
    ENS_ALL_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  SchafferFunctionN1<TestType> sch;
  const double lowerBound = -1000;
  const double upperBound = 1000;
  const ElemType expectedLowerBound = 0;
  const ElemType expectedUpperBound = 2;

  NSGA2 opt(
      20, 300, 0.5, 0.5, 1e-3, 1e-6, lowerBound, upperBound);

  typedef decltype(sch.objectiveA) ObjectiveTypeA;
  typedef decltype(sch.objectiveB) ObjectiveTypeB;

  // We allow a few trials in case of poor convergence.
  bool success = false;
  for (size_t trial = 0; trial < 3; ++trial)
  {
    TestType coords = sch.GetInitialPoint();
    std::tuple<ObjectiveTypeA, ObjectiveTypeB> objectives =
      sch.GetObjectives();

    arma::Cube<ElemType> paretoFront, paretoSet;
    opt.Optimize(objectives, coords, paretoFront, paretoSet);

    bool allInRange = true;

    for (size_t solutionIdx = 0; solutionIdx < paretoSet.n_slices;
         ++solutionIdx)
    {
      ElemType val = arma::as_scalar(paretoSet.slice(solutionIdx));
      if (!IsInBounds<ElemType>(val, expectedLowerBound, expectedUpperBound))
      {
        allInRange = false;
        break;
      }
    }

    if (allInRange)
    {
      success = true;
      break;
    }
  }

  REQUIRE(success == true);
}

TEMPLATE_TEST_CASE("NSGA2_SchafferFunctionN1VectorBounds", "[NSGA2]",
    ENS_ALL_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  // This test can be a little flaky, so we try it a few times.
  SchafferFunctionN1<TestType> sch;
  const arma::vec lowerBound = {-1000};
  const arma::vec upperBound = {1000};
  const ElemType expectedLowerBound = 0;
  const ElemType expectedUpperBound = 2;

  NSGA2 opt(
      20, 300, 0.5, 0.5, 1e-3, 1e-6, lowerBound, upperBound);

  typedef decltype(sch.objectiveA) ObjectiveTypeA;
  typedef decltype(sch.objectiveB) ObjectiveTypeB;

  bool success = false;
  for (size_t trial = 0; trial < 3; ++trial)
  {
    TestType coords = sch.GetInitialPoint();
    std::tuple<ObjectiveTypeA, ObjectiveTypeB> objectives = sch.GetObjectives();

    arma::Cube<ElemType> paretoFront, paretoSet;
    opt.Optimize(objectives, coords, paretoFront, paretoSet);

    bool allInRange = true;

    for (size_t solutionIdx = 0; solutionIdx < paretoSet.n_slices;
         ++solutionIdx)
    {
      ElemType val = arma::as_scalar(paretoSet.slice(solutionIdx));
      if (!IsInBounds<ElemType>(val, expectedLowerBound, expectedUpperBound))
      {
        allInRange = false;
        break;
      }
    }

    if (allInRange)
    {
      success = true;
      break;
    }
  }

  REQUIRE(success == true);
}

/**
 * Optimize for the Fonseca Fleming function using NSGA-II optimizer.
 */
TEMPLATE_TEST_CASE("NSGA2_FonsecaFlemingFunctionElemTypeBounds", "[NSGA2]",
    ENS_ALL_CPU_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  FonsecaFlemingFunction<TestType> fon;

  const double lowerBound = -4;
  const double upperBound = 4;
  const double tolerance = 1e-6;
  const double strength = 1e-4;
  const ElemType expectedLowerBound = -1 / sqrt(ElemType(3));
  const ElemType expectedUpperBound = 1 / sqrt(ElemType(3));

  NSGA2 opt(20, 300, 0.6, 0.3, strength, tolerance, lowerBound, upperBound);

  typedef decltype(fon.objectiveA) ObjectiveTypeA;
  typedef decltype(fon.objectiveB) ObjectiveTypeB;

  TestType coords = fon.GetInitialPoint();
  std::tuple<ObjectiveTypeA, ObjectiveTypeB> objectives = fon.GetObjectives();

  arma::Cube<ElemType> paretoFront, paretoSet;
  opt.Optimize(objectives, coords, paretoFront, paretoSet);

  bool allInRange = true;

  for (size_t solutionIdx = 0; solutionIdx < paretoSet.n_slices; ++solutionIdx)
  {
    const TestType solution = paretoSet.slice(solutionIdx);
    ElemType valX = arma::as_scalar(solution(0));
    ElemType valY = arma::as_scalar(solution(1));
    ElemType valZ = arma::as_scalar(solution(2));

    if (!IsInBounds<ElemType>(valX, expectedLowerBound, expectedUpperBound) ||
        !IsInBounds<ElemType>(valY, expectedLowerBound, expectedUpperBound) ||
        !IsInBounds<ElemType>(valZ, expectedLowerBound, expectedUpperBound))
    {
      allInRange = false;
      break;
    }
  }

  REQUIRE(allInRange);
}

/**
 * Optimize for the Fonseca Fleming function using NSGA-II optimizer.
 */
TEMPLATE_TEST_CASE("NSGA2_FonsecaFlemingFunctionVectorBounds", "[NSGA2]",
    ENS_ALL_CPU_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  FonsecaFlemingFunction<TestType> fon;

  const arma::vec lowerBound = {-4, -4, -4};
  const arma::vec upperBound = {4, 4, 4};
  const double tolerance = 1e-6;
  const double strength = 1e-4;
  const ElemType expectedLowerBound = -1 / sqrt(ElemType(3));
  const ElemType expectedUpperBound = 1 / sqrt(ElemType(3));

  NSGA2 opt(20, 300, 0.6, 0.3, strength, tolerance, lowerBound, upperBound);

  typedef decltype(fon.objectiveA) ObjectiveTypeA;
  typedef decltype(fon.objectiveB) ObjectiveTypeB;

  TestType coords = fon.GetInitialPoint();
  std::tuple<ObjectiveTypeA, ObjectiveTypeB> objectives = fon.GetObjectives();

  arma::Cube<ElemType> paretoFront, paretoSet;
  opt.Optimize(objectives, coords, paretoFront, paretoSet);

  bool allInRange = true;

  for (size_t solutionIdx = 0; solutionIdx < paretoSet.n_slices; ++solutionIdx)
  {
    const TestType solution = paretoSet.slice(solutionIdx);
    ElemType valX = arma::as_scalar(solution(0));
    ElemType valY = arma::as_scalar(solution(1));
    ElemType valZ = arma::as_scalar(solution(2));

    if (!IsInBounds<ElemType>(valX, expectedLowerBound, expectedUpperBound) ||
        !IsInBounds<ElemType>(valY, expectedLowerBound, expectedUpperBound) ||
        !IsInBounds<ElemType>(valZ, expectedLowerBound, expectedUpperBound))
    {
      allInRange = false;
      break;
    }
  }

  REQUIRE(allInRange);
}

/**
 * Test against the first problem of ZDT Test Suite.  ZDT-1 is a 30
 * variable-2 objective problem with a convex Pareto Front.
 *
 * NOTE: For the sake of runtime, only ZDT-1 is tested against the
 * algorithm. Others have been tested separately.
 */
TEMPLATE_TEST_CASE("NSGA2_ZDTONEFunction", "[NSGA2]", ENS_ALL_CPU_TEST_TYPES)
{
  //! Parameters taken from original ZDT Paper.
  ZDT1<TestType> zdt1(100);
  const double lowerBound = 0;
  const double upperBound = 1;
  const double tolerance = 1e-6;
  const double mutationRate = 1e-2;
  const double crossoverRate = 0.8;
  const double strength = 1e-4;

  NSGA2 opt(100, 250, crossoverRate, mutationRate, strength,
      tolerance, lowerBound, upperBound);

  typedef decltype(zdt1.objectiveF1) ObjectiveTypeA;
  typedef decltype(zdt1.objectiveF2) ObjectiveTypeB;

  TestType coords = zdt1.GetInitialPoint();
  std::tuple<ObjectiveTypeA, ObjectiveTypeB> objectives =
      zdt1.GetObjectives();

  opt.Optimize(objectives, coords);

  // Refer to the zdt1 implementation for g objective implementation.
  // The optimal g value is taken from the docs of zdt1.
  size_t numVariables = coords.size();
  double sum = arma::accu(coords(arma::span(1, numVariables - 1), 0));
  double g = 1. + 9. * sum / (static_cast<double>(numVariables - 1));

  REQUIRE(g == Approx(1.0).margin(0.99));
}

// Counting objectives for the offspring regression test below.
struct NSGA2CountingObjectiveA
{
  size_t* evaluations;
  explicit NSGA2CountingObjectiveA(size_t& evaluations) :
      evaluations(&evaluations)
  { /* Nothing to do here. */ }

  template<typename MatType>
  typename MatType::elem_type Evaluate(const MatType& x) const
  {
    ++*evaluations;
    return x(0) * x(0);
  }
};

struct NSGA2CountingObjectiveB
{
  size_t* evaluations;
  explicit NSGA2CountingObjectiveB(size_t& evaluations) :
      evaluations(&evaluations)
  { /* Nothing to do here. */ }

  template<typename MatType>
  typename MatType::elem_type Evaluate(const MatType& x) const
  {
    ++*evaluations;
    const typename MatType::elem_type d = x(0) - 2;
    return d * d;
  }
};

TEST_CASE("NSGA2_EvaluatesOffspring", "[NSGA2]")
{
  // Offspring must be evaluated/sorted and the front paired with the set.
  size_t evaluationsA = 0, evaluationsB = 0;
  NSGA2CountingObjectiveA objA(evaluationsA);
  NSGA2CountingObjectiveB objB(evaluationsB);
  std::tuple<NSGA2CountingObjectiveA, NSGA2CountingObjectiveB> objectives(
      objA, objB);

  arma::mat x(1, 1);
  x(0) = 1.0;
  arma::cube paretoFront, paretoSet;
  NSGA2 opt(20, 5, 0.5, 0.3, 1e-3, 1e-6, -5.0, 5.0);
  arma::arma_rng::set_seed(42);
  const double returned = opt.Optimize(objectives, x, paretoFront, paretoSet);

  // 2 * populationSize candidates per generation, one evaluation each.
  REQUIRE(evaluationsA == 200);
  REQUIRE(evaluationsB == 200);
  // x^2 + (x - 2)^2 >= 2 everywhere; zero columns would return 0.
  REQUIRE(returned > 1.9);

  REQUIRE(paretoSet.n_slices == paretoFront.n_slices);
  REQUIRE(paretoSet.n_slices > 0);
  for (size_t i = 0; i < paretoSet.n_slices; ++i)
  {
    const double v = paretoSet.slice(i)(0);
    REQUIRE(paretoFront.slice(i)(0) == Approx(v * v).margin(1e-9));
    REQUIRE(paretoFront.slice(i)(1) ==
        Approx((v - 2) * (v - 2)).margin(1e-9));
  }
}
