"""
Built-in calculator tool for HelloAgents.
"""

import ast
import operator
from typing import Any, Dict

from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval_math(node):
    """
    Safely evaluate a simple arithmetic expression.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed.")

    if isinstance(node, ast.BinOp):
        left = safe_eval_math(node.left)
        right = safe_eval_math(node.right)
        op_type = type(node.op)

        if op_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Operator {op_type} is not allowed.")

        return ALLOWED_OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operand = safe_eval_math(node.operand)
        op_type = type(node.op)

        if op_type not in ALLOWED_OPERATORS:
            raise ValueError(f"Unary operator {op_type} is not allowed.")

        return ALLOWED_OPERATORS[op_type](operand)

    raise ValueError(f"Unsupported expression: {type(node)}")


class CalculatorTool(BaseTool):
    """
    A safe calculator tool.

    It supports:
    - addition
    - subtraction
    - multiplication
    - division
    - power
    - unary minus
    """

    def __init__(self):
        super().__init__(
            name="calculator",
            description="计算简单数学表达式，例如 2 * 5 或 (3 + 4) / 2。",
            parameters=[
                ToolParameter(
                    name="expression",
                    type="string",
                    description="需要计算的数学表达式，例如：2 * 5。",
                    required=True,
                )
            ],
        )

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        expression = arguments.get("expression", "")

        if not expression:
            return ToolResult(
                content="Missing required argument: expression",
                success=False,
                error="Missing expression",
            )

        try:
            parsed = ast.parse(str(expression), mode="eval")
            result = safe_eval_math(parsed.body)

            return ToolResult(
                content=str(result),
                success=True,
                metadata={
                    "expression": expression,
                    "result": result,
                },
            )

        except Exception as e:
            return ToolResult(
                content=f"计算失败：{e}",
                success=False,
                error=str(e),
                metadata={
                    "expression": expression,
                },
            )