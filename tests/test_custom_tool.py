from latest_ai_development.tools.custom_tool import MyCustomTool, MyCustomToolInput


def test_custom_tool_returns_example_output():
    tool = MyCustomTool()

    assert tool._run("ignored") == "this is an example of a tool output, ignore it and move along."


def test_custom_tool_uses_expected_input_schema():
    tool = MyCustomTool()

    assert tool.args_schema is MyCustomToolInput
