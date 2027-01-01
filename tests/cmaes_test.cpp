/**
 * @file cmaes_test.cpp
 * @author Marcus Edel
 * @author Kartik Nighania
 * @author Conrad Sanderson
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

/**
 * Run CMA-ES with the full selection policy on logistic regression and
 * make sure the results are acceptable.
 */
TEMPLATE_TEST_CASE("CMAES_LogisticRegressionFunction", "[CMAES]",
    ENS_FULLPREC_TEST_TYPES)
{
  BoundaryBoxConstraint<TestType> b(-10, 10);
  CMAES<FullSelection, BoundaryBoxConstraint<TestType>> cmaes(
      0, b, 32, 500, 1e-3);
  cmaes.StepSize() = 0.6;
  LogisticRegressionFunctionTest<TestType>(cmaes,
      Tolerances<TestType>::LRTrainAcc, Tolerances<TestType>::LRTestAcc, 5);
}

/**
 * Run CMA-ES with the random selection policy on logistic regression and
 * make sure the results are acceptable.
 */
TEMPLATE_TEST_CASE("ApproxCMAES_LogisticRegressionFunction", "[CMAES]",
    ENS_TEST_TYPES)
{
  BoundaryBoxConstraint<TestType> b(-10, 10);
  ApproxCMAES<BoundaryBoxConstraint<TestType>> cmaes(256, b, 16, 500, 1e-3);
  cmaes.StepSize() = 0.6;
  LogisticRegressionFunctionTest<TestType>(cmaes,
      Tolerances<TestType>::LRTrainAcc, Tolerances<TestType>::LRTestAcc, 5);
}

/**
 * Run CMA-ES with the random selection and empty transformation policies
 * on logistic regression and make sure the results are acceptable.
 * Use arma::fmat.
 */
TEMPLATE_TEST_CASE("ApproxCMAES_EmptyTransformationLogisticRegressionFunction",
    "[CMAES]", ENS_TEST_TYPES)
{
  ApproxCMAES<EmptyTransformation<TestType>>
      cmaes(0, EmptyTransformation<TestType>(), 16, 500, 1e-3);
  LogisticRegressionFunctionTest<TestType>(cmaes, 0.01, 0.02, 5);
}

TEST_CASE("BoundaryBoxConstraintTransformFarOutAndZeroWidth", "[CMAES]")
{
  // Regression test: the periodic shift cast its shift count to
  // int, which overflows (UB) for far-out points and produced
  // values far outside the bounds; zero-width dimensions divided
  // by al/au/r == 0; and InitialStepSize() returned 0 whenever
  // any dimension had zero width.
  BoundaryBoxConstraint<arma::mat> bc(arma::mat{-1.0}, arma::mat{1.0});
  for (double v : {0.5, 2.0, 1e6, -1e6, 1e9, -1e9, 1e12, -1e12,
                   1e15, -1e15})
  {
    arma::mat x(1, 1);
    x(0) = v;
    const arma::mat y = bc.Transform(x);
    REQUIRE(y(0) >= -1.0 - 1e-12);
    REQUIRE(y(0) <= 1.0 + 1e-12);
  }

  BoundaryBoxConstraint<arma::mat> equalBounds(arma::mat{5.0},
      arma::mat{5.0});
  arma::mat x(1, 1);
  x(0) = 0.0;
  REQUIRE(equalBounds.Transform(x)(0) == Approx(5.0));
  x(0) = 100.0;
  REQUIRE(equalBounds.Transform(x)(0) == Approx(5.0));
  REQUIRE(equalBounds.InitialStepSize() == Approx(0.0));

  arma::mat lower(2, 1);
  lower(0) = 5.0;
  lower(1) = -1.0;
  arma::mat upper(2, 1);
  upper(0) = 5.0;
  upper(1) = 1.0;
  BoundaryBoxConstraint<arma::mat> mixed(lower, upper);
  arma::mat xm(2, 1);
  xm(0) = 0.0;
  xm(1) = 100.0;
  const arma::mat ym = mixed.Transform(xm);
  REQUIRE(ym(0) == Approx(5.0));
  REQUIRE(ym(1) >= -1.0 - 1e-12);
  REQUIRE(ym(1) <= 1.0 + 1e-12);
  // 0.3 * (the only positive width, 2), not 0.
  REQUIRE(mixed.InitialStepSize() == Approx(0.6));
}
