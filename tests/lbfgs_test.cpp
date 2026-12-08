/**
 * @file lbfgs_test.cpp
 * @author Ryan Curtin
 * @author Marcus Edel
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

using namespace ens;
using namespace ens::test;

// NOTE: L-BFGS depends on the squared gradient norm and the squared norm of
// different of gradients between iterations, and this can be much too large to
// be represented by FP16.  So, we have only one FP16 test case.

TEMPLATE_TEST_CASE("LBFGS_RosenbrockFunction", "[LBFGS]",
    ENS_FULLPREC_TEST_TYPES, ENS_SPARSE_TEST_TYPES)
{
  L_BFGS lbfgs;
  lbfgs.MaxIterations() = 10000;

  FunctionTest<RosenbrockFunction, TestType>(lbfgs,
      Tolerances<TestType>::LargeObj,
      Tolerances<TestType>::LargeCoord);
}

/**
 * Test the L-BFGS optimizer using an arma::mat with the Rosenbrock function and
 * a sparse gradient.
 */
TEMPLATE_TEST_CASE("LBFGS_RosenbrockGradFunction", "[LBFGS]",
    ENS_SPARSE_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  RosenbrockFunction f;
  L_BFGS lbfgs;
  lbfgs.MaxIterations() = 10000;

  arma::Mat<ElemType> coords = f.GetInitialPoint<arma::Col<ElemType> >();
  lbfgs.Optimize<RosenbrockFunction, arma::Mat<ElemType>, TestType>(f, coords);

  ElemType finalValue = f.Evaluate(coords);

  REQUIRE(finalValue == Approx(0.0).margin(Tolerances<TestType>::Obj));
  REQUIRE(coords(0) == Approx(1.0).epsilon(Tolerances<TestType>::Coord));
  REQUIRE(coords(1) == Approx(1.0).epsilon(Tolerances<TestType>::Coord));
}

TEMPLATE_TEST_CASE("LBFGS_ColvilleFunction", "[LBFGS]", ENS_TEST_TYPES)
{
  L_BFGS lbfgs;
  lbfgs.MaxIterations() = 10000;
  FunctionTest<ColvilleFunction, TestType>(lbfgs,
      Tolerances<TestType>::LargeObj,
      Tolerances<TestType>::LargeCoord);
}

TEMPLATE_TEST_CASE("LBFGS_WoodFunction", "[LBFGS]", ENS_FULLPREC_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  L_BFGS lbfgs;
  // Special tolerances: L-BFGS with floats will converge too early.
  const double tol = std::is_same<ElemType, float>::value ? 20.0 : 1e-8;
  FunctionTest<WoodFunction, TestType>(lbfgs, ElemType(tol),
      ElemType(tol / 10));
}

/**
 * Tests the L-BFGS optimizer using the generalized Rosenbrock function.  This
 * is actually multiple tests, increasing the dimension by powers of 2, from 4
 * dimensions to 1024 dimensions.
 */
TEMPLATE_TEST_CASE("LBFGS_GeneralizedRosenbrockFunction", "[LBFGS]",
    ENS_FULLPREC_CPU_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  for (size_t i = 2; i < 10; i++)
  {
    // Dimension: powers of 2
    size_t dim = std::pow(2.0, i);

    GeneralizedRosenbrockFunction f(dim);
    L_BFGS lbfgs(20);
    lbfgs.MaxIterations() = 10000;

    TestType coords = f.GetInitialPoint<TestType>();
    lbfgs.Optimize(f, coords);

    ElemType finalValue = f.Evaluate(coords);

    // Test the output to make sure it is correct.
    REQUIRE(finalValue == Approx(0.0).margin(Tolerances<TestType>::Obj));
    for (size_t j = 0; j < dim; j++)
      REQUIRE(coords(j) == Approx(1.0).epsilon(Tolerances<TestType>::Coord));
  }
}

// This test will work with all test types (including FP16), but we leave the
// tolerances quite loose.
TEMPLATE_TEST_CASE("LBFGS_GeneralizedRosenbrockFunctionLoose", "[LBFGS]",
    ENS_ALL_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  GeneralizedRosenbrockFunction f(2);
  L_BFGS lbfgs(20);
  lbfgs.MaxIterations() = 1000;
  // For FP16, to keep the gradient different norm small enough, we must limit
  // the step size.
  if (sizeof(ElemType) < 4)
    lbfgs.MaxStep() = 0.15;

  TestType coords = f.GetInitialPoint<TestType>();
  lbfgs.Optimize(f, coords);

  ElemType finalValue = f.Evaluate(coords);

  // Test the output to make sure it is correct.
  REQUIRE(finalValue ==
      Approx(0.0).margin(50 * Tolerances<TestType>::LargeObj));
  REQUIRE(coords(0) ==
        Approx(1.0).margin(50 * Tolerances<TestType>::LargeCoord));
  REQUIRE(coords(1) ==
        Approx(1.0).margin(50 * Tolerances<TestType>::LargeCoord));
}

TEMPLATE_TEST_CASE("LBFGS_RosenbrockWoodFunction", "[LBFGS]",
    ENS_FULLPREC_TEST_TYPES)
{
  typedef typename TestType::elem_type ElemType;

  L_BFGS lbfgs;
  lbfgs.MaxIterations() = 10000;
  // Special tolerances: L-BFGS with floats will converge too early.
  const double tol = std::is_same<ElemType, float>::value ? 20.0 : 1e-8;
  FunctionTest<RosenbrockWoodFunction, TestType>(lbfgs, ElemType(tol),
      ElemType(tol / 10));
}

/**
 * Objective whose line search from -1.8 accepts an earlier trial than the last
 * one it evaluates.  f(x) = 0.02 x^2 + 4 tanh(5 (x + 0.15)).
 */
class LBFGSLineSearchRidgeFunction
{
 public:
  template<typename MatType>
  typename MatType::elem_type Evaluate(const MatType& coordinates) const
  {
    const typename MatType::elem_type x = coordinates(0);
    Note(coordinates);
    return 0.02 * x * x + 4.0 * std::tanh(5.0 * (x + 0.15));
  }

  template<typename MatType, typename GradType>
  void Gradient(const MatType& coordinates, GradType& gradient) const
  {
    const typename MatType::elem_type x = coordinates(0);
    const typename MatType::elem_type th = std::tanh(5.0 * (x + 0.15));
    const typename MatType::elem_type sech2 = 1.0 - th * th;
    Note(coordinates);
    gradient.set_size(arma::size(coordinates));
    gradient(0) = 0.04 * x + 20.0 * sech2;
  }

  template<typename MatType, typename GradType>
  typename MatType::elem_type EvaluateWithGradient(const MatType& coordinates,
                                                   GradType& gradient) const
  {
    Gradient(coordinates, gradient);
    return Evaluate(coordinates);
  }

  const arma::mat& LastCoordinates() const { return lastCoordinates; }

 private:
  template<typename MatType>
  void Note(const MatType& coordinates) const
  {
    lastCoordinates = arma::mat(coordinates);
  }

  mutable arma::mat lastCoordinates;
};

struct LBFGSAcceptedPointWatch
{
  bool mismatched;

  LBFGSAcceptedPointWatch() : mismatched(false)
  { }

  template<typename OptimizerType, typename FunctionType, typename MatType>
  bool StepTaken(OptimizerType& /* optimizer */,
                 FunctionType& function,
                 const MatType& coordinates)
  {
    if (arma::norm(coordinates - function.LastCoordinates()) > 1e-8)
      mismatched = true;

    return false;
  }
};

/**
 * From x = -1.8, L-BFGS tries more than one step size and keeps -0.8.
 * Optimize() must return the objective at that point, and the gradient used
 * for the next Hessian update must be the gradient there.
 */
TEST_CASE("LBFGS_LineSearchGradientMatchesAcceptedPoint", "[LBFGS]")
{
  LBFGSLineSearchRidgeFunction function;
  LBFGSAcceptedPointWatch watch;
  L_BFGS lbfgs;
  lbfgs.MaxIterations() = 1;

  arma::mat coordinates(1, 1);
  coordinates(0) = -1.8;
  const double reported = lbfgs.Optimize(function, coordinates, watch);

  REQUIRE(watch.mismatched == false);
  REQUIRE(coordinates(0) == Approx(-0.8).margin(1e-8));

  const double value = function.Evaluate(coordinates);
  REQUIRE(reported == Approx(value).margin(1e-8));
}
