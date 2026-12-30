# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import unittest

import numpy as np
import onnx
import onnxruntime as ort
import parameterized
import pytest
from onnxscript import FLOAT, script
from onnxscript import opset18 as op

import onnx_ir as ir
from onnx_ir.passes.common import common_subexpression_elimination, unused_removal


@pytest.mark.parametrize(
    ("attribute", "positive", "negative"),
    [
        ("value_float", "0.0", "-0.0"),
        ("value_floats", "[0.0]", "[-0.0]"),
    ],
)
def test_signed_zero_float_attributes_are_not_csed(
    attribute: str, positive: str, negative: str
) -> None:
    inputs = {"x": np.array([1.0, -2.0], dtype=np.float32)}
    expected = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    model = ir.from_onnx_text(
        f"""<ir_version: 10, opset_import: ["" : 18]>
        signed_zero(float[2] x) => (float[2] positive, float[2] negative) {{
            zp = Constant <{attribute}={positive}> ()
            zn = Constant <{attribute}={negative}> ()
            dp = Div (x, zp)
            dn = Div (x, zn)
            positive = Sigmoid (dp)
            negative = Sigmoid (dn)
        }}"""
    )
    for output in model.graph.outputs:
        output.shape = ir.Shape([2])
    before = ir.to_proto(model)
    onnx.checker.check_model(before, full_check=True)
    original = ort.InferenceSession(
        before.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, inputs)
    result = common_subexpression_elimination.CommonSubexpressionEliminationPass()(model)
    after = ir.to_proto(result.model)
    onnx.checker.check_model(after, full_check=True)
    actual = ort.InferenceSession(
        after.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, inputs)
    for original_output, actual_output, expected_output in zip(original, actual, expected):
        np.testing.assert_array_equal(original_output, expected_output)
        np.testing.assert_array_equal(actual_output, expected_output)
    assert not result.modified


def _apply_cse_and_compare(model: ir.Model) -> ir.passes.PassResult:
    """Apply CSE and check that the model stays valid with unchanged results."""
    inputs = {"x": np.array([3.0, 1.0, 2.0, 1.0], dtype=np.float32)}
    before = ir.to_proto(model)
    onnx.checker.check_model(before, full_check=True)
    original = ort.InferenceSession(
        before.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, inputs)
    result = common_subexpression_elimination.CommonSubexpressionEliminationPass()(model)
    after = ir.to_proto(result.model)
    onnx.checker.check_model(after, full_check=True)
    actual = ort.InferenceSession(
        after.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, inputs)
    for original_output, actual_output in zip(original, actual):
        np.testing.assert_array_equal(original_output, actual_output)
    return result


@pytest.mark.parametrize(
    ("outputs", "body", "unique_count", "modified"),
    [
        pytest.param(
            "float[U] a, int64[N] i",
            """a, "" = Unique (x)
            b, j = Unique (x)
            i = Identity (j)""",
            2,
            False,
            id="omitted_first_used_by_node",
        ),
        pytest.param(
            "float[U] a, int64[N] j",
            """a, "" = Unique (x)
            b, j = Unique (x)""",
            2,
            False,
            id="omitted_first_used_by_graph_output",
        ),
        pytest.param(
            "float[U] a, int64[N] k, float[U] c",
            """a, k = Unique (x)
            b, "" = Unique (x)
            c = Neg (b)""",
            1,
            True,
            id="omitted_second",
        ),
        pytest.param(
            "float[U] a, int64[N] i, int64[N] k",
            """a, "" = Unique (x)
            b, j = Unique (x)
            c, l = Unique (x)
            i = Identity (j)
            k = Identity (l)""",
            2,
            True,
            id="later_duplicate_reuses_complete_node",
        ),
    ],
)
def test_cse_with_omitted_optional_outputs(
    outputs: str, body: str, unique_count: int, modified: bool
) -> None:
    model = ir.from_onnx_text(
        f"""<ir_version: 10, opset_import: ["" : 18]>
        omitted_outputs (float[4] x) => ({outputs}) {{
            {body}
        }}"""
    )
    result = _apply_cse_and_compare(model)
    unique_nodes = [node for node in result.model.graph if node.op_type == "Unique"]
    assert len(unique_nodes) == unique_count
    assert result.modified == modified


def test_cse_after_unused_optional_output_is_removed() -> None:
    model = ir.from_onnx_text(
        """<ir_version: 10, opset_import: ["" : 18]>
        unused_output (float[4] x) => (float[U] a, int64[N] v, int64[N] i, int64[N] w) {
            a, u, v = Unique (x)
            b, j, w = Unique (x)
            i = Identity (j)
        }"""
    )
    unused_removal.RemoveUnusedNodesPass()(model)
    assert model.graph[0].outputs[1].name == ""
    _apply_cse_and_compare(model)
    assert sum(node.op_type == "Unique" for node in model.graph) == 2


class TestCommonSubexpressionEliminationPass(unittest.TestCase):
    @parameterized.parameterized.expand(
        [
            ("equal_multibyte", [b"AB", b"CD"], [b"AB", b"CD"], True),
            ("equal_raw_bytes", [b"\xff\x00", b""], [b"\xff\x00", b""], True),
            ("trailing_nul", [b"a"], [b"a\x00"], False),
            ("empty_string", [b""], [b"\x00"], False),
            ("element_boundaries", [b"a\x00", b"b"], [b"a", b"\x00b"], False),
            ("empty_tensor", [], [], True),
        ]
    )
    def test_string_constants_compared_by_contents(self, _, left, right, should_merge):
        for backing in ("sequence", "object", "proto"):
            with self.subTest(backing=backing):
                constants = []
                for data in (left, right):
                    # Allocate independent bytes objects to expose reference-based keys.
                    data = [bytes(bytearray(s)) for s in data]
                    if backing == "proto":
                        tensor = ir.serde.TensorProtoTensor(
                            onnx.TensorProto(
                                data_type=onnx.TensorProto.STRING,
                                dims=[len(data)],
                                string_data=data,
                            )
                        )
                    elif backing == "object":
                        tensor = ir.StringTensor(np.array(data, dtype=object))
                    else:
                        tensor = ir.StringTensor(data, shape=ir.Shape([len(data)]))
                    constants.append(
                        ir.node("Constant", inputs=[], attributes={"value": tensor})
                    )
                concat = ir.node(
                    "Concat",
                    inputs=[constant.outputs[0] for constant in constants],
                    attributes={"axis": 0},
                )
                model = ir.Model(
                    ir.Graph(
                        inputs=[],
                        outputs=concat.outputs,
                        nodes=[*constants, concat],
                        opset_imports={"": 18},
                    ),
                    ir_version=8,
                )
                result = common_subexpression_elimination.CommonSubexpressionEliminationPass()(
                    model
                )
                self.assertEqual(result.modified, should_merge)
                self.assertEqual(len(model.graph), 2 if should_merge else 3)
                self.assertEqual(concat.inputs[0] is concat.inputs[1], should_merge)

    @parameterized.parameterized.expand(
        [
            ("unicode", np.array(["caf\u00e9"])),
            ("fixed_bytes", np.array([b"caf\xc3\xa9"], dtype="S12")),
        ]
    )
    def test_string_constants_with_different_numpy_dtypes_are_csed(self, _, array):
        tensors = (
            ir.tensor(array),
            ir.StringTensor([b"caf\xc3\xa9"], shape=ir.Shape([1])),
        )
        constants = [
            ir.node("Constant", inputs=[], attributes={"value": tensor}) for tensor in tensors
        ]
        concat = ir.node(
            "Concat",
            inputs=[node.outputs[0] for node in constants],
            attributes={"axis": 0},
        )
        model = ir.Model(
            ir.Graph(
                inputs=[],
                outputs=concat.outputs,
                nodes=[*constants, concat],
                opset_imports={"": 18},
            ),
            ir_version=8,
        )
        result = common_subexpression_elimination.CommonSubexpressionEliminationPass()(model)
        self.assertTrue(result.modified)
        self.assertEqual(len(model.graph), 2)
        self.assertIs(concat.inputs[0], concat.inputs[1])

    def check_graph(
        self,
        model: ir.Model,
        inputs: list[ir.Value],
        delta_nodes: list[int],
        size_limit: int = 10,
    ):
        """Check if the model applied the CSE pass correctly.

        Args:
            model: The model to check.
            inputs: The inputs to the model.
            delta_nodes: The expected change in the number of nodes in the model.
                         The length of this list should match the number of graphs
                         in the model. (to support subgraphs in the future)
            size_limit: The maximum size of the tensor to be csed. If the tensor contains
                        number of elements larger than size_limit, it will not be csed.

        Raises:
            AssertionError: If the model does not match the expected number of nodes or outputs.

        """
        assert len(list(model.graphs())) == len(delta_nodes)
        # Log all results from the original model.
        # 1. model graph node counts
        original_graphs_node_count = np.array([graph.num_nodes() for graph in model.graphs()])
        model_proto = ir.serde.serialize_model(model)

        # 2. model outputs
        ort_inputs = {
            k.name: np.random.rand(*v.shape).astype(np.float32)
            for k, v in zip(model.graph.inputs, inputs)
        }
        original_model_session = ort.InferenceSession(model_proto.SerializeToString())
        original_model_results = original_model_session.run(None, ort_inputs)

        result = common_subexpression_elimination.CommonSubexpressionEliminationPass(
            size_limit=size_limit
        )(model)

        result_graphs_node_count = np.array([graph.num_nodes() for graph in model.graphs()])
        # Check if the number of nodes in the model is correct
        self.assertTrue(
            np.array_equal(
                original_graphs_node_count, np.add(result_graphs_node_count, delta_nodes)
            )
        )
        self.assertEqual(
            result.modified, any(original_graphs_node_count > result_graphs_node_count)
        )

        result_proto = ir.serde.serialize_model(result.model)
        result_session = ort.InferenceSession(result_proto.SerializeToString())
        result_results = result_session.run(None, ort_inputs)

        # Check if the models produce the same output
        # with the same inputs
        for idx, original_model_result in enumerate(original_model_results):
            np.testing.assert_allclose(
                original_model_result, result_results[idx], rtol=1e-5, atol=1e-5
            )

    def test_duplicate_operations_are_csed(self):
        """Test if the same operations are CSEd.

        def test_simple(self):
            def f(x):
                a = x.cos()
                b = x.cos()
                c = a + a
                d = b + b
                return c + d

            x = torch.randn(2, 2)
        """

        @script()
        def test_model(x: FLOAT[2, 2]) -> FLOAT[2, 2]:
            a = op.Cos(x)
            b = op.Cos(x)
            c = a + a
            d = b + b
            return c + d

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)

        self.check_graph(model, [np.random.rand(2, 2)], delta_nodes=[2])

    def test_more_operations_in_duplicated_operations_is_csed(self):
        """Test if the same operations are CSEd.

        def test_simple(self):
            def f(x):
                a = x.cos().sin()
                b = x.cos().sin()
                c = a + a
                d = b + b
                return c + d

            x = torch.randn(2, 2)
        """

        @script()
        def test_model(x: FLOAT[1]) -> FLOAT[1]:
            a = op.Sin(op.Cos(x))
            b = op.Sin(op.Cos(x))
            c = a + a
            d = b + b
            return c + d

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        self.check_graph(model, [np.random.rand(1)], delta_nodes=[3])

    def test_multiple_same_ops_with_attributes_are_csed(self):
        """Test if multiple same ops are CSEd.

        def f(x):
            a = x.sum()
            b = x.sum()
            c = x.sum()
            d = x.sum()
            return a + b + c + d

        x = torch.randn(2, 2)

        """

        @script()
        def test_model(x: FLOAT[2, 2]) -> FLOAT[2, 2]:
            a = op.ReduceSum(x, keepdims=False)
            b = op.ReduceSum(x, keepdims=False)
            c = op.ReduceSum(x, keepdims=False)
            d = op.ReduceSum(x, keepdims=False)
            return a + b + c + d

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        self.check_graph(model, [np.random.rand(2, 2)], delta_nodes=[3])

    def test_the_ops_with_the_same_inputs_but_different_attributes_are_not_csed(self):
        """Test if the ops with the same inputs but different attributes are not CSEd.

        def f(x):
            a = x.sum()
            b = x.sum(keepdims=True)
            c = x.sum()
            d = x.sum(keepdims=True)
            return a + b + c + d

        x = torch.randn(2, 2)

        """

        @script()
        def test_model(x: FLOAT[2, 2]) -> FLOAT[2, 2]:
            a = op.ReduceSum(x, keepdims=False)
            b = op.ReduceSum(x, keepdims=True)
            return a + b

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        self.check_graph(model, [np.random.rand(2, 2)], delta_nodes=[0])

    def test_control_flow_if_ops_are_not_csed_as_graph_attr_is_not_matched(self):
        """Test if control flow ops are not CSEd.

        def f(a, b):
            rank = a.rank()
            if rank == 2:
                result1 = a - b
            else:
                result1 = a + b
            if rank == 2:
                result2 = a - b
            else:
                result2 = a + b
            return result1 + result2

        x = torch.randn(2, 2)

        """

        @script()
        def test_model(a: FLOAT[2, 2], b: FLOAT[2, 2]) -> FLOAT[2, 2]:
            rank = op.Size(op.Shape(a))
            if rank == 2:
                result1 = a - b
            else:
                result1 = a + b
            if rank == 2:
                result2 = a - b
            else:
                result2 = a + b
            return result1 + result2

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        self.check_graph(
            model, [np.random.rand(2, 2), np.random.rand(2, 2)], delta_nodes=[3, 0, 0, 0, 0]
        )

    def test_the_nodes_following_control_flow_ops_are_csed(self):
        """Test if the nodes following control flow ops are CSEd.

        def f(a, b):
            rank = a.rank()
            if rank == 2:
                x = a - b
            else:
                x = a + b
            a = x.cos().sin()
            b = x.cos().sin()
            c = a + a
            d = b + b
            return c + d

            x = torch.randn(2, 2)

        """

        @script()
        def test_model(a: FLOAT[2, 2], b: FLOAT[2, 2]) -> FLOAT[2, 2]:
            rank = op.Size(op.Shape(a))
            if rank == 2:
                x = a - b
            else:
                x = a + b
            a = op.Sin(op.Cos(x))
            b = op.Sin(op.Cos(x))
            c = a + a
            d = b + b
            return c + d

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        self.check_graph(
            model, [np.random.rand(2, 2), np.random.rand(2, 2)], delta_nodes=[3, 0, 0]
        )

    def test_graph_output_value_replacement_preserves_name(self):
        @script()
        def test_model(x: FLOAT[2, 2]) -> tuple[FLOAT[2, 2], FLOAT[2, 2]]:
            a = op.Cos(x)
            b = op.Cos(x)
            return a + b, b

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        # Set custom output names
        output_name_0 = "my_output_0"
        output_name_1 = "my_output_1"
        model.graph.outputs[0].name = output_name_0
        model.graph.outputs[1].name = output_name_1
        original_output_value_0 = model.graph.outputs[0]
        original_output_value_1 = model.graph.outputs[1]

        # Run CSE pass
        result = common_subexpression_elimination.CommonSubexpressionEliminationPass()(model)
        new_output_value_0 = result.model.graph.outputs[0]
        new_output_value_1 = result.model.graph.outputs[1]

        # The Value objects should be replaced (different id)
        self.assertIs(original_output_value_0, new_output_value_0)
        self.assertIsNot(original_output_value_1, new_output_value_1)
        # But the names should be preserved
        self.assertEqual(new_output_value_0.name, output_name_0)
        self.assertEqual(new_output_value_1.name, output_name_1)

    def test_identity_inserted_when_both_outputs_are_graph_outputs(self):
        @script()
        def test_model(x: FLOAT[2, 2]) -> tuple[FLOAT[2, 2], FLOAT[2, 2]]:
            a = op.Cos(x)
            b = op.Cos(x)
            return a, b

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        # Set custom output names
        output_name_0 = "output0"
        output_name_1 = "output1"
        model.graph.outputs[0].name = output_name_0
        model.graph.outputs[1].name = output_name_1

        # Run CSE pass
        result = common_subexpression_elimination.CommonSubexpressionEliminationPass()(model)
        new_graph = result.model.graph

        # There should be an Identity node in the graph
        identity_nodes = [node for node in new_graph if node.op_type == "Identity"]
        self.assertTrue(
            identity_nodes, "No Identity node inserted for duplicated graph outputs."
        )

        # The outputs should still have the correct names
        self.assertEqual(new_graph.outputs[0].name, output_name_0)
        self.assertEqual(new_graph.outputs[1].name, output_name_1)

    def test_training_dropout_evaluations_are_not_csed(self) -> None:
        model = ir.from_onnx_text(
            """<ir_version: 10, opset_import: ["" : 18]>
            dropout_pair (float[8] x) => (bool[8] disagreement) {
                ratio = Constant <value_float=0.5> ()
                training = Constant <value=bool training_flag {1}> ()
                a, ma = Dropout (x, ratio, training)
                b, mb = Dropout (x, ratio, training)
                disagreement = Xor (ma, mb)
            }"""
        )
        onnx.checker.check_model(ir.to_proto(model), full_check=True)
        result = common_subexpression_elimination.CommonSubexpressionEliminationPass()(model)
        onnx.checker.check_model(ir.to_proto(result.model), full_check=True)
        self.assertEqual(sum(node.op_type == "Dropout" for node in result.model.graph), 2)
        xor = next(node for node in result.model.graph if node.op_type == "Xor")
        self.assertIsNot(xor.inputs[0], xor.inputs[1])
        self.assertFalse(result.modified)

    def test_non_deterministic_ops_are_not_csed(self):
        """Test if non-deterministic ops are not CSEd.

        def f(x):
            a = x.random_uniform()
            b = x.random_uniform()
            return a + b
        """

        @script()
        def test_model(x: FLOAT[2, 2]) -> FLOAT[2, 2]:
            a = op.RandomUniform(shape=[2, 2])
            b = op.RandomUniform(shape=[2, 2])
            return a + b + x

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        self.check_graph(model, [np.random.rand(2, 2)], delta_nodes=[0])

    def test_the_constant_nodes_have_the_same_tensor_are_csed(self):
        """Test if the constant nodes with the same tensor are CSEd.

        def f(x):
            a = x + [1, 2]
            b = x + [1, 2]
            return a + b
        """

        @script()
        def test_model(x: FLOAT[2, 2]) -> FLOAT[2, 2]:
            a = op.Add(x, op.Constant(value=np.array([1.0, 2.0], dtype=np.float32)))
            b = op.Add(x, op.Constant(value=np.array([1.0, 2.0], dtype=np.float32)))
            return a + b

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        # Add and Constant nodes should be CSEd
        self.check_graph(model, [np.random.rand(2, 2)], delta_nodes=[2])

    def test_the_constant_nodes_with_the_tensors_larger_than_size_limit_are_not_csed(self):
        """Test if the constant nodes with the tensors larger than size limit are not CSEd.

        def f(x):
            a = x + [1, 2, 3, 4]
            b = x + [1, 2, 3, 4]
            return a + b
        """

        @script()
        def test_model(x: FLOAT[4, 4]) -> FLOAT[4, 4]:
            a = op.Add(x, op.Constant(value=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)))
            b = op.Add(x, op.Constant(value=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)))
            return a + b

        model_proto = test_model.to_model_proto()
        model = ir.serde.deserialize_model(model_proto)
        # Add and Constant nodes should not be CSEd
        self.check_graph(model, [np.random.rand(4, 4)], delta_nodes=[0], size_limit=3)
