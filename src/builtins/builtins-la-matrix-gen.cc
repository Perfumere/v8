
#include "src/builtins/builtins-la-matrix-gen.h"

namespace v8 {
namespace internal {

#include "src/codegen/define-code-stub-assembler-macros.inc"

// -----------------------------------------------------------------------------

void LaMatrixBuiltinsAssembler::Mat4x4Multiply(TNode<RawPtrT> out_ptr, TNode<RawPtrT> a_ptr, TNode<RawPtrT> b_ptr) {
  // 将 RawPtrT 转换为 IntPtrT 以便进行地址计算和SIMD加载
  TNode<IntPtrT> out_data = ReinterpretCast<IntPtrT>(out_ptr);
  TNode<IntPtrT> a_data = ReinterpretCast<IntPtrT>(a_ptr);
  TNode<IntPtrT> b_data = ReinterpretCast<IntPtrT>(b_ptr);

  // 使用SIMD 128位向量 (4个float32)
  // 加载矩阵A的4列作为向量
  TNode<Simd128T> a_col0 = LoadSimd128(a_data);  // a00, a10, a20, a30
  TNode<Simd128T> a_col1 = LoadSimd128(IntPtrAdd(a_data, IntPtrConstant(16)));
  TNode<Simd128T> a_col2 = LoadSimd128(IntPtrAdd(a_data, IntPtrConstant(32)));
  TNode<Simd128T> a_col3 = LoadSimd128(IntPtrAdd(a_data, IntPtrConstant(48)));

  // 加载矩阵B的4列作为向量
  TNode<Simd128T> b_col0 = LoadSimd128(b_data);
  TNode<Simd128T> b_col1 = LoadSimd128(IntPtrAdd(b_data, IntPtrConstant(16)));
  TNode<Simd128T> b_col2 = LoadSimd128(IntPtrAdd(b_data, IntPtrConstant(32)));
  TNode<Simd128T> b_col3 = LoadSimd128(IntPtrAdd(b_data, IntPtrConstant(48)));

  // 计算结果矩阵的每一列
  // out_col0 = A * b_col0
  TNode<Simd128T> out_col0 = F32x4Mul(a_col0, F32x4Splat(F32x4ExtractLane(b_col0, 0)));
  out_col0 = F32x4Qfma(a_col1, F32x4Splat(F32x4ExtractLane(b_col0, 1)), out_col0);
  out_col0 = F32x4Qfma(a_col2, F32x4Splat(F32x4ExtractLane(b_col0, 2)), out_col0);
  out_col0 = F32x4Qfma(a_col3, F32x4Splat(F32x4ExtractLane(b_col0, 3)), out_col0);

    // out_col1 = A * b_col1
  TNode<Simd128T> out_col1 = F32x4Mul(a_col0, F32x4Splat(F32x4ExtractLane(b_col1, 0)));
  out_col1 = F32x4Qfma(a_col1, F32x4Splat(F32x4ExtractLane(b_col1, 1)), out_col1);
  out_col1 = F32x4Qfma(a_col2, F32x4Splat(F32x4ExtractLane(b_col1, 2)), out_col1);
  out_col1 = F32x4Qfma(a_col3, F32x4Splat(F32x4ExtractLane(b_col1, 3)), out_col1);

    // out_col2 = A * b_col2
  TNode<Simd128T> out_col2 = F32x4Mul(a_col0, F32x4Splat(F32x4ExtractLane(b_col2, 0)));
  out_col2 = F32x4Qfma(a_col1, F32x4Splat(F32x4ExtractLane(b_col2, 1)), out_col2);
  out_col2 = F32x4Qfma(a_col2, F32x4Splat(F32x4ExtractLane(b_col2, 2)), out_col2);
  out_col2 = F32x4Qfma(a_col3, F32x4Splat(F32x4ExtractLane(b_col2, 3)), out_col2);

    // out_col3 = A * b_col3
  TNode<Simd128T> out_col3 = F32x4Mul(a_col0, F32x4Splat(F32x4ExtractLane(b_col3, 0)));
  out_col3 = F32x4Qfma(a_col1, F32x4Splat(F32x4ExtractLane(b_col3, 1)), out_col3);
  out_col3 = F32x4Qfma(a_col2, F32x4Splat(F32x4ExtractLane(b_col3, 2)), out_col3);
  out_col3 = F32x4Qfma(a_col3, F32x4Splat(F32x4ExtractLane(b_col3, 3)), out_col3);

  // 存储结果
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, out_data, out_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, out_data, IntPtrConstant(16), out_col1);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, out_data, IntPtrConstant(32), out_col2);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, out_data, IntPtrConstant(48), out_col3);
}

void LaMatrixBuiltinsAssembler::Mat3x3Multiply(TNode<RawPtrT> out_ptr, TNode<RawPtrT> a_ptr, TNode<RawPtrT> b_ptr) {
  TNode<IntPtrT> out_data = ReinterpretCast<IntPtrT>(out_ptr);
  TNode<IntPtrT> a_data = ReinterpretCast<IntPtrT>(a_ptr);
  TNode<IntPtrT> b_data = ReinterpretCast<IntPtrT>(b_ptr);

  TNode<Simd128T> a_col0 = LoadSimd128(a_data);
  TNode<Simd128T> a_col1 = LoadSimd128(IntPtrAdd(a_data, IntPtrConstant(12)));
  TNode<Simd128T> a_col2 = LoadSimd128(IntPtrAdd(a_data, IntPtrConstant(24)));

  // 加载矩阵B的4列作为向量
  TNode<Simd128T> b_col0 = LoadSimd128(b_data);
  TNode<Simd128T> b_col1 = LoadSimd128(IntPtrAdd(b_data, IntPtrConstant(12)));
  TNode<Simd128T> b_col2 = LoadSimd128(IntPtrAdd(b_data, IntPtrConstant(24)));

  // 计算结果矩阵的每一列
  TNode<Simd128T> out_col0 = F32x4Mul(a_col0, F32x4Splat(F32x4ExtractLane(b_col0, 0)));
  out_col0 = F32x4Qfma(a_col1, F32x4Splat(F32x4ExtractLane(b_col0, 1)), out_col0);
  out_col0 = F32x4Qfma(a_col2, F32x4Splat(F32x4ExtractLane(b_col0, 2)), out_col0);

  TNode<Simd128T> out_col1 = F32x4Mul(a_col0, F32x4Splat(F32x4ExtractLane(b_col1, 0)));
  out_col1 = F32x4Qfma(a_col1, F32x4Splat(F32x4ExtractLane(b_col1, 1)), out_col1);
  out_col1 = F32x4Qfma(a_col2, F32x4Splat(F32x4ExtractLane(b_col1, 2)), out_col1);

  TNode<Simd128T> out_col2 = F32x4Mul(a_col0, F32x4Splat(F32x4ExtractLane(b_col2, 0)));
  out_col2 = F32x4Qfma(a_col1, F32x4Splat(F32x4ExtractLane(b_col2, 1)), out_col2);
  out_col2 = F32x4Qfma(a_col2, F32x4Splat(F32x4ExtractLane(b_col2, 2)), out_col2);

  // 存储结果
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, out_data, out_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, out_data, IntPtrConstant(12), out_col1);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, out_data, IntPtrConstant(24), F32x4ExtractLane(out_col2, 0));
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, out_data, IntPtrConstant(28), F32x4ExtractLane(out_col2, 1));
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, out_data, IntPtrConstant(32), F32x4ExtractLane(out_col2, 2));
}

// 4x4 Matrix transformation builtins
void LaMatrixBuiltinsAssembler::Mat4TranslateImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y, TNode<Float32T> z) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);

  // M' = M · T
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(16)));
  TNode<Simd128T> col2 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(32)));
  TNode<Simd128T> col3 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(48)));
  TNode<Simd128T> x_vec = F32x4Splat(x);
  TNode<Simd128T> y_vec = F32x4Splat(y);
  TNode<Simd128T> z_vec = F32x4Splat(z);

  // 新的第4列 = col0*x + col1*y + col2*z + col3
  TNode<Simd128T> new_col3 = F32x4Mul(col0, x_vec);
  new_col3 = F32x4Qfma(col1, y_vec, new_col3);
  new_col3 = F32x4Qfma(col2, z_vec, new_col3);
  new_col3 = F32x4Add(new_col3, col3);

  // 存储新的第4列
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(48), new_col3);
}

void LaMatrixBuiltinsAssembler::Mat4RotateXImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(16)));
  TNode<Simd128T> col2 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(32)));

  // 绕X轴旋转矩阵：
  // [1   0      0     0]
  // [0  cos θ  sin θ  0]
  // [0 -sin θ  cos θ  0]
  // [0   0      0     1]

  // 新的第2列 = col1 * cos + col2 * sin
  TNode<Simd128T> cos_vec = F32x4Splat(cos_val);
  TNode<Simd128T> sin_vec = F32x4Splat(sin_val);
  TNode<Simd128T> new_col1 = F32x4Mul(col1, cos_vec);
  new_col1 = F32x4Qfma(col2, sin_vec, new_col1);

  // 新的第3列 = col1 * (-sin) + col2 * cos
  TNode<Simd128T> neg_sin_vec = F32x4Splat(Float32Sub(Float32Constant(0.0f), sin_val));
  TNode<Simd128T> new_col2 = F32x4Mul(col1, neg_sin_vec);
  new_col2 = F32x4Qfma(col2, cos_vec, new_col2);

  // 存储结果（只有第2、3列改变）
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(16), new_col1);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(32), new_col2);
}

void LaMatrixBuiltinsAssembler::Mat4RotateYImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col2 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(32)));

  // 绕Y轴旋转矩阵：
  // [cos θ   0  -sin θ  0]
  // [  0     1    0     0]
  // [sin θ   0   cos θ  0]
  // [  0     0    0     1]

  TNode<Simd128T> cos_vec = F32x4Splat(cos_val);
  TNode<Simd128T> sin_vec = F32x4Splat(sin_val);
  TNode<Simd128T> neg_sin_vec = F32x4Splat(Float32Sub(Float32Constant(0.0f), sin_val));

  // 新的第1列 = col0 * cos + col2 * (-sin)
  TNode<Simd128T> new_col0 = F32x4Mul(col0, cos_vec);
  new_col0 = F32x4Qfma(col2, neg_sin_vec, new_col0);

  // 新的第3列 = col0 * sin + col2 * cos
  TNode<Simd128T> new_col2 = F32x4Mul(col0, sin_vec);
  new_col2 = F32x4Qfma(col2, cos_vec, new_col2);

  // 存储结果（只有第1、3列改变）
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, new_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(32), new_col2);
}

void LaMatrixBuiltinsAssembler::Mat4RotateZImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(16)));

  // 绕Z轴旋转矩阵：
  // [ cos θ  sin θ  0  0]
  // [-sin θ  cos θ  0  0]
  // [   0      0    1  0]
  // [   0      0    0  1]

  TNode<Simd128T> cos_vec = F32x4Splat(cos_val);
  TNode<Simd128T> sin_vec = F32x4Splat(sin_val);
  TNode<Simd128T> neg_sin_vec = F32x4Splat(Float32Sub(Float32Constant(0.0f), sin_val));

  // 新的第1列 = col0 * cos + col1 * (-sin)
  TNode<Simd128T> new_col0 = F32x4Mul(col0, cos_vec);
  new_col0 = F32x4Qfma(col1, neg_sin_vec, new_col0);

  // 新的第2列 = col0 * sin + col1 * cos
  TNode<Simd128T> new_col1 = F32x4Mul(col0, sin_vec);
  new_col1 = F32x4Qfma(col1, cos_vec, new_col1);

  // 存储结果（只有第1、2列改变）
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, new_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(16), new_col1);
}

void LaMatrixBuiltinsAssembler::Mat4RotateImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val, TNode<Float32T> axis_x, TNode<Float32T> axis_y, TNode<Float32T> axis_z) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);
  TNode<Float32T> one_minus_cos = Float32Sub(Float32Constant(1.0f), cos_val);

  // 归一化轴向量
  TNode<Float32T> len_sq = Float32Add(Float32Add(Float32Mul(axis_x, axis_x), Float32Mul(axis_y, axis_y)), Float32Mul(axis_z, axis_z));
  TNode<Float32T> len = Float32Sqrt(len_sq);
  TNode<Float32T> inv_len = Float32Div(Float32Constant(1.0f), len);
  TNode<Float32T> x = Float32Mul(axis_x, inv_len);
  TNode<Float32T> y = Float32Mul(axis_y, inv_len);
  TNode<Float32T> z = Float32Mul(axis_z, inv_len);

  // 使用Rodrigues旋转公式构建旋转矩阵
  // R = I + sin(θ)*K + (1-cos(θ))*K²
  // 其中 K 是反对称矩阵

  // 计算旋转矩阵元素
  TNode<Float32T> xx = Float32Mul(x, x);
  TNode<Float32T> yy = Float32Mul(y, y);
  TNode<Float32T> zz = Float32Mul(z, z);
  TNode<Float32T> xy = Float32Mul(x, y);
  TNode<Float32T> xz = Float32Mul(x, z);
  TNode<Float32T> yz = Float32Mul(y, z);

  // 旋转矩阵元素
  TNode<Float32T> r00 = Float32Add(cos_val, Float32Mul(one_minus_cos, xx));
  TNode<Float32T> r01 = Float32Add(Float32Mul(one_minus_cos, xy), Float32Mul(sin_val, z));
  TNode<Float32T> r02 = Float32Sub(Float32Mul(one_minus_cos, xz), Float32Mul(sin_val, y));

  TNode<Float32T> r10 = Float32Sub(Float32Mul(one_minus_cos, xy), Float32Mul(sin_val, z));
  TNode<Float32T> r11 = Float32Add(cos_val, Float32Mul(one_minus_cos, yy));
  TNode<Float32T> r12 = Float32Add(Float32Mul(one_minus_cos, yz), Float32Mul(sin_val, x));

  TNode<Float32T> r20 = Float32Add(Float32Mul(one_minus_cos, xz), Float32Mul(sin_val, y));
  TNode<Float32T> r21 = Float32Sub(Float32Mul(one_minus_cos, yz), Float32Mul(sin_val, x));
  TNode<Float32T> r22 = Float32Add(cos_val, Float32Mul(one_minus_cos, zz));

  // 加载当前矩阵的列
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(16)));
  TNode<Simd128T> col2 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(32)));

  // 计算新的列向量 M' = M * R
  // 新的第1列
  TNode<Simd128T> new_col0 = F32x4Mul(col0, F32x4Splat(r00));
  new_col0 = F32x4Qfma(col1, F32x4Splat(r10), new_col0);
  new_col0 = F32x4Qfma(col2, F32x4Splat(r20), new_col0);

  // 新的第2列
  TNode<Simd128T> new_col1 = F32x4Mul(col0, F32x4Splat(r01));
  new_col1 = F32x4Qfma(col1, F32x4Splat(r11), new_col1);
  new_col1 = F32x4Qfma(col2, F32x4Splat(r21), new_col1);

  // 新的第3列
  TNode<Simd128T> new_col2 = F32x4Mul(col0, F32x4Splat(r02));
  new_col2 = F32x4Qfma(col1, F32x4Splat(r12), new_col2);
  new_col2 = F32x4Qfma(col2, F32x4Splat(r22), new_col2);

  // 存储结果（前3列改变，第4列不变）
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, new_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(16), new_col1);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(32), new_col2);
}

void LaMatrixBuiltinsAssembler::Mat4ScaleImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y, TNode<Float32T> z) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);

  // 缩放矩阵：
  // [x  0  0  0]
  // [0  y  0  0]
  // [0  0  z  0]
  // [0  0  0  1]

  // 加载当前矩阵的列
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(16)));
  TNode<Simd128T> col2 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(32)));

  // 新的第1列 = col0 * x
  TNode<Simd128T> new_col0 = F32x4Mul(col0, F32x4Splat(x));

  // 新的第2列 = col1 * y
  TNode<Simd128T> new_col1 = F32x4Mul(col1, F32x4Splat(y));

  // 新的第3列 = col2 * z
  TNode<Simd128T> new_col2 = F32x4Mul(col2, F32x4Splat(z));

  // 存储结果（前3列改变，第4列不变）
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, new_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(16), new_col1);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(32), new_col2);
}

// 3x3 Matrix transformation builtins
void LaMatrixBuiltinsAssembler::Mat3TranslateImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);

  // M' = M · T
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(12)));
  TNode<Simd128T> col2 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(24)));
  TNode<Simd128T> x_vec = F32x4Splat(x);
  TNode<Simd128T> y_vec = F32x4Splat(y);

  // 新的第3列 = col0*x + col1*y + col2
  TNode<Simd128T> new_col2 = F32x4Mul(col0, x_vec);
  new_col2 = F32x4Qfma(col1, y_vec, new_col2);
  new_col2 = F32x4Add(new_col2, col2);

  // 存储新的第3列
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, data, IntPtrConstant(24), F32x4ExtractLane(new_col2, 0));
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, data, IntPtrConstant(28), F32x4ExtractLane(new_col2, 1));
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, data, IntPtrConstant(32), F32x4ExtractLane(new_col2, 2));
}

void LaMatrixBuiltinsAssembler::Mat3RotateImpl(TNode<RawPtrT> ptr, TNode<Float32T> sin_val, TNode<Float32T> cos_val) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);

  // M' = M · R
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(12)));
  TNode<Float32T> m20 = Load<Float32T>(IntPtrAdd(data, IntPtrConstant(24)));
  
  TNode<Simd128T> cos_vec = F32x4Splat(cos_val);
  TNode<Simd128T> sin_vec = F32x4Splat(sin_val);
  TNode<Simd128T> neg_sin_vec = F32x4Splat(Float32Sub(Float32Constant(0.0f), sin_val));

  // 新的第1列 = col0 * cos + col1 * sin
  TNode<Simd128T> new_col0 = F32x4Mul(col0, cos_vec);
  new_col0 = F32x4Qfma(col1, sin_vec, new_col0);

  // 新的第2列 = col0 * (-sin) + col1 * cos
  TNode<Simd128T> new_col1 = F32x4Mul(col0, neg_sin_vec);
  new_col1 = F32x4Qfma(col1, cos_vec, new_col1);

  // 存储结果（前2列改变，恢复m20分量）
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, new_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(12), new_col1);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, data, IntPtrConstant(24), m20);
}

void LaMatrixBuiltinsAssembler::Mat3ScaleImpl(TNode<RawPtrT> ptr, TNode<Float32T> x, TNode<Float32T> y) {
  TNode<IntPtrT> data = ReinterpretCast<IntPtrT>(ptr);

  // M' = M · S
  TNode<Simd128T> col0 = LoadSimd128(data);
  TNode<Simd128T> col1 = LoadSimd128(IntPtrAdd(data, IntPtrConstant(12)));
  TNode<Float32T> m20 = Load<Float32T>(IntPtrAdd(data, IntPtrConstant(24)));
  
  TNode<Simd128T> x_vec = F32x4Splat(x);
  TNode<Simd128T> y_vec = F32x4Splat(y);

  // 新的第1列 = col0 * x
  TNode<Simd128T> new_col0 = F32x4Mul(col0, x_vec);

  // 新的第2列 = col1 * y
  TNode<Simd128T> new_col1 = F32x4Mul(col1, y_vec);

  // 存储结果（前2列改变，恢复m20分量）
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, new_col0);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kSimd128, data, IntPtrConstant(12), new_col1);
  UnsafeStoreNoWriteBarrier(MachineRepresentation::kFloat32, data, IntPtrConstant(24), m20);
}

#include "src/codegen/undef-code-stub-assembler-macros.inc"

}  // namespace internal
}  // namespace v8
