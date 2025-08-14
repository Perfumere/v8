#ifndef V8_BUILTINS_BUILTINS_LA_MATRIX_GEN_H_
#define V8_BUILTINS_BUILTINS_LA_MATRIX_GEN_H_

#include "src/codegen/code-stub-assembler.h"

namespace v8 {
namespace internal {

class LaMatrixBuiltinsAssembler : public CodeStubAssembler {
 public:
  explicit LaMatrixBuiltinsAssembler(compiler::CodeAssemblerState* state)
      : CodeStubAssembler(state) {}

  void Mat4x4Multiply(TNode<RawPtrT> out_ptr, TNode<RawPtrT> a_ptr, TNode<RawPtrT> b_ptr);
  void Mat3x3Multiply(TNode<RawPtrT> out_ptr, TNode<RawPtrT> a_ptr, TNode<RawPtrT> b_ptr);
  void Mat4TranslateImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y, TNode<Float32T> z);
  void Mat4RotateXImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val);
  void Mat4RotateYImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val);
  void Mat4RotateZImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val);
  void Mat4RotateImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val, TNode<Float32T> axis_x, TNode<Float32T> axis_y, TNode<Float32T> axis_z);
  void Mat4ScaleImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y, TNode<Float32T> z);
  
  // Mat3 transformation functions
  void Mat3TranslateImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y);
  void Mat3RotateImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val);
  void Mat3ScaleImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y);
};

}  // namespace internal
}  // namespace v8

#endif  // V8_BUILTINS_BUILTINS_LA_MATRIX_GEN_H_
