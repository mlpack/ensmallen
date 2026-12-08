/**
 * @file schwefel_function_impl.hpp
 * @author Marcus Edel
 *
 * Implementation of the Schwefel function.
 *
 * ensmallen is free software; you may redistribute it and/or modify it under
 * the terms of the 3-clause BSD license.  You should have received a copy of
 * the 3-clause BSD license along with ensmallen.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef ENSMALLEN_PROBLEMS_SCHWEFEL_FUNCTION_IMPL_HPP
#define ENSMALLEN_PROBLEMS_SCHWEFEL_FUNCTION_IMPL_HPP

// In case it hasn't been included yet.
#include "schwefel_function.hpp"

namespace ens {
namespace test {

inline SchwefelFunction::SchwefelFunction(const size_t n) :
    n(n),
    visitationOrder(arma::linspace<arma::Row<size_t> >(0, n - 1, n))

{
  initialPoint.set_size(n, 1);
  initialPoint.fill(-300);
}

inline void SchwefelFunction::Shuffle()
{
  visitationOrder = arma::shuffle(
      arma::linspace<arma::Row<size_t> >(0, n - 1, n));
}

template<typename MatType>
typename MatType::elem_type SchwefelFunction::Evaluate(
    const MatType& coordinates,
    const size_t begin,
    const size_t batchSize) const
{
  // f(x) = 418.9829 * d - sum_i x_i sin(sqrt(|x_i|)).  The constant is split
  // across coordinates so a separable batch still adds up to the full value.
  typename MatType::elem_type sum = 0;
  for (size_t j = begin; j < begin + batchSize; ++j)
  {
    const size_t p = visitationOrder[j];
    sum += coordinates(p) * std::sin(std::sqrt(std::abs(coordinates(p))));
  }

  return typename MatType::elem_type(418.9829) * batchSize - sum;
}

template<typename MatType>
typename MatType::elem_type SchwefelFunction::Evaluate(
    const MatType& coordinates) const
{
  return Evaluate(coordinates, 0, NumFunctions());
}

template<typename MatType, typename GradType>
inline void SchwefelFunction::Gradient(const MatType& coordinates,
                                       const size_t begin,
                                       GradType& gradient,
                                       const size_t batchSize) const
{
  gradient.zeros(n, 1);

  for (size_t j = begin; j < begin + batchSize; ++j)
  {
    const size_t p = visitationOrder[j];
    // Derivative of x sin(sqrt(|x|)), subtracted because the objective
    // subtracts that term.
    const typename MatType::elem_type x = coordinates(p);
    const typename MatType::elem_type root = std::sqrt(std::abs(x));
    gradient(p) += -(std::pow(x, 2) * std::cos(root) /
        (2 * std::pow(std::abs(x), 1.5)) + std::sin(root));
  }
}

template<typename MatType, typename GradType>
inline void SchwefelFunction::Gradient(const MatType& coordinates,
                                       GradType& gradient)
{
  Gradient(coordinates, 0, gradient, NumFunctions());
}

} // namespace test
} // namespace ens

#endif
