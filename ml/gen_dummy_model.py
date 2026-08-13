"""Generate a tiny dummy ONNX classifier (opset 13) so the extension's full
inference path can be smoke-tested before the real model is trained.
Input [1,3,224,224] float32 NCHW, output [1,2] logits (class 1 = AI).
Deterministic; scores are meaningless — mechanics test only."""
import numpy as np
import onnx
from onnx import helper, TensorProto

rng = np.random.default_rng(323)

w1 = (rng.standard_normal((8, 3, 3, 3)) * 0.1).astype(np.float32)
b1 = (rng.standard_normal((8,)) * 0.1).astype(np.float32)
w2 = (rng.standard_normal((2, 8, 1, 1)) * 0.1).astype(np.float32)
b2 = (rng.standard_normal((2,)) * 0.1).astype(np.float32)

nodes = [
    helper.make_node("Conv", ["img", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    helper.make_node("Relu", ["c1"], ["r1"]),
    helper.make_node("GlobalAveragePool", ["r1"], ["gap"]),
    helper.make_node("Conv", ["gap", "w2", "b2"], ["logits"]),
    helper.make_node("Flatten", ["logits"], ["out"], axis=1),
]
graph = helper.make_graph(
    nodes,
    "dummy-detector",
    [helper.make_tensor_value_info("img", TensorProto.FLOAT, [1, 3, 224, 224])],
    [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2])],
    initializer=[
        helper.make_tensor("w1", TensorProto.FLOAT, w1.shape, w1.tobytes(), raw=True),
        helper.make_tensor("b1", TensorProto.FLOAT, b1.shape, b1.tobytes(), raw=True),
        helper.make_tensor("w2", TensorProto.FLOAT, w2.shape, w2.tobytes(), raw=True),
        helper.make_tensor("b2", TensorProto.FLOAT, b2.shape, b2.tobytes(), raw=True),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 9
onnx.checker.check_model(model)
onnx.save(model, r"G:/poidh-ai-image-detector/src/assets/model.onnx")
print("dummy model written, size bytes:", len(model.SerializeToString()))

# sanity: run it with onnxruntime CPU
import onnxruntime as ort
sess = ort.InferenceSession(r"G:/poidh-ai-image-detector/src/assets/model.onnx")
x = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
out = sess.run(None, {"img": x})[0]
print("ORT sanity output:", out.round(3).tolist())
