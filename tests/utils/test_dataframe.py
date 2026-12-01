import pandas as pd

from private_gpt.utils.dataframe import df_to_minimal_markdown


def test_pipe_in_cell_does_not_add_columns() -> None:
    df = pd.DataFrame({"op|code": ["a|b", "c"], "value": ["1", "2"]})

    assert df_to_minimal_markdown(df) == (
        "| op\\|code | value |\n| - | - |\n| a\\|b | 1 |\n| c | 2 |\n"
    )
