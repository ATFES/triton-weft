#ifndef WEFT_X86_ARRAY_PACKETS_H
#define WEFT_X86_ARRAY_PACKETS_H
#include "mlir/IR/Builders.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace weft::x86 {
// A producer computes the payload and validity for the requested column(s).
// Without one, the reducer reads those values from the two storage arrays.
using PacketProducer =
    llvm::function_ref<mlir::FailureOr<std::pair<mlir::Value, mlir::Value>>(
        mlir::Value column, int64_t lanes)>;
mlir::FailureOr<std::pair<mlir::Value, mlir::Value>> reduceArrayPackets(
    mlir::OpBuilder &b, mlir::Location loc, mlir::Value data, mlir::Value valid,
    mlir::Value base, mlir::Value stride, mlir::Value count,
    mlir::Value identity, mlir::vector::CombiningKind kind,
    llvm::StringRef scalarOperation, unsigned vectorBits,
    mlir::Attribute sourceScope, PacketProducer producer = nullptr);
}
#endif
