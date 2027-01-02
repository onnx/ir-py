# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import onnx

import onnx_ir as ir


class GraphCompositionTest(unittest.TestCase):
    def test_repeated_composition_copies_and_renames_values_and_initializers(self):
        x = ir.Value(name="x", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape([1]))
        weight = ir.Value(
            name="weight",
            const_value=ir.Tensor(np.array([2], dtype=np.float32), name="weight"),
        )
        add = ir.Node("", "Add", [x, weight], name="add")
        add.outputs[0].type = x.type
        add.outputs[0].shape = x.shape
        source = ir.Graph(
            [x], add.outputs, nodes=[add], initializers=[weight], opset_imports={"": 18}
        )
        input_value = ir.Value(
            name="x", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape([1])
        )
        target = ir.Graph([input_value], [], nodes=[], opset_imports={"": 18}, name="target")

        first = source(input_value)
        second = source(first[0])
        target.outputs.extend(second)

        self.assertEqual(len(target), 2)
        self.assertIs(target[0].inputs[0], input_value)
        self.assertIs(target[1].inputs[0], first[0])
        self.assertIsNot(target[0], add)
        self.assertIsNot(target[0].inputs[1], weight)
        self.assertIsNot(target[0].inputs[1], target[1].inputs[1])
        self.assertEqual(len(target.initializers), 2)
        self.assertEqual(len({target[0].outputs[0].name, target[1].outputs[0].name}), 2)
        self.assertEqual(len({target[0].name, target[1].name}), 2)
        self.assertEqual(weight.name, "weight")
        self.assertEqual(weight.const_value.name, "weight")
        self.assertEqual(len(source), 1)
        self.assertIs(source[0], add)
        onnx.checker.check_model(ir.serde.serialize_model(ir.Model(target, ir_version=10)))

    def test_inputs_outputs_initializers_and_opsets(self):
        x = ir.Value(name="x", const_value=ir.Tensor(np.array([1], dtype=np.float32)))
        const = ir.Value(name="const", const_value=ir.Tensor(np.array([2], dtype=np.float32)))
        source = ir.Graph(
            [x], [x, const], nodes=[], initializers=[x, const], opset_imports={"custom": 1}
        )
        actual = ir.Value(name="actual")
        target = ir.Graph([actual], [], nodes=[])

        first, second = source(actual)
        self.assertIs(first, actual)
        self.assertIs(second.graph, target)
        self.assertEqual(list(target.initializers), ["const"])
        self.assertEqual(target.opset_imports, {"custom": 1})
        self.assertEqual(target.outputs, [])

    def test_renamed_external_tensor_has_independent_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            np.array([2], dtype=np.float32).tofile(os.path.join(directory, "weights.bin"))
            tensor = ir.ExternalTensor(
                "weights.bin",
                offset=0,
                length=4,
                dtype=ir.DataType.FLOAT,
                shape=ir.Shape([1]),
                name="weight",
                base_dir=directory,
            )
            tensor.numpy()
            x = ir.Value(name="x")
            weight = ir.Value(name="weight", const_value=tensor)
            node = ir.Node("", "Add", [x, weight])
            source = ir.Graph([x], node.outputs, nodes=[node], initializers=[weight])
            actual = ir.Value(name="weight")
            target = ir.Graph([actual], [], nodes=[])

            source(actual)
            copied = next(iter(target.initializers.values())).const_value
            self.assertIsNot(copied, tensor)
            copied.numpy()
            copied.release()
            np.testing.assert_array_equal(tensor.numpy(), [2])
            tensor.release()

    def test_nested_graph_captures_are_remapped_and_names_do_not_shadow(self):
        x = ir.Value(name="x")
        condition = ir.Value(name="cond")
        branch_node = ir.Node("", "Identity", [x])
        branch = ir.Graph([], branch_node.outputs, nodes=[branch_node])
        if_node = ir.Node(
            "",
            "If",
            [condition],
            [
                ir.AttrGraph("then_branch", branch),
                ir.AttrGraph("else_branch", branch.clone(allow_outer_scope_values=True)),
            ],
        )
        source = ir.Graph([x, condition], if_node.outputs, nodes=[if_node])
        actual = ir.Value(name=branch_node.outputs[0].name)
        actual_condition = ir.Value(name="condition")
        target = ir.Graph([actual, actual_condition], [], nodes=[])

        (output,) = source(actual, actual_condition)
        new_branch = output.producer().attributes["then_branch"].as_graph()
        self.assertIs(new_branch[0].inputs[0], actual)
        self.assertNotEqual(new_branch[0].outputs[0].name, actual.name)
        self.assertIs(branch_node.inputs[0], x)
        self.assertEqual(len(target), 1)

    def test_invalid_calls_do_not_mutate_graphs(self):
        x = ir.Value(name="x")
        node = ir.Node("", "Identity", [x])
        source = ir.Graph([x], node.outputs, nodes=[node], opset_imports={"": 18})
        actual = ir.Value(name="actual")
        target = ir.Graph([actual], [], nodes=[], opset_imports={"": 17})
        other = ir.Value(name="other")

        with self.assertRaisesRegex(ValueError, "expects 1 inputs"):
            source()
        with self.assertRaisesRegex(ValueError, "same destination graph"):
            source(other)
        with self.assertRaisesRegex(TypeError, "must be Values"):
            source(None)
        with self.assertRaisesRegex(ValueError, "Opset version mismatch"):
            source(actual)
        self.assertEqual(len(target), 0)
        self.assertEqual(actual.uses(), ())
        self.assertEqual(target.opset_imports, {"": 17})
        self.assertIs(node.inputs[0], x)

    def test_repeated_formal_inputs_and_no_inputs(self):
        x = ir.Value(name="x")
        source = ir.Graph([x, x], [x], nodes=[])
        a, b = ir.Value(name="a"), ir.Value(name="b")
        ir.Graph([a, b], [], nodes=[])
        with self.assertRaisesRegex(ValueError, "repeated graph input"):
            source(a, b)
        self.assertEqual(source(a, a), (a,))
        with self.assertRaisesRegex(ValueError, "without inputs"):
            ir.Graph([], [], nodes=[])()


if __name__ == "__main__":
    unittest.main()
