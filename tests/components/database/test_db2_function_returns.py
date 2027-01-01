"""DB2 LUW exposes an unnamed scalar return as a C catalog row."""

from unittest.mock import Mock

from sqlalchemy import Connection, Engine

from private_gpt.components.database.function_inspector import (
    DatabaseFunctionsInspector,
)


def test_db2_scalar_return_is_not_lost_before_the_input_parameters() -> None:
    connection = Mock(spec=Connection, closed=False)
    connection.execute.return_value = [
        ("SHOP", "ORDER_TOTAL", None, None, "DECIMAL", "C"),
        ("SHOP", "ORDER_TOTAL", None, "P_ID", "INTEGER", "P"),
    ]
    engine = Mock(spec=Engine)
    engine.dialect = Mock(name="db2")
    engine.dialect.name = "db2"
    engine.connect.return_value = connection
    inspector = DatabaseFunctionsInspector(engine, connection, "db2://localhost/shop")

    (function,) = inspector.get_objects("SHOP")
    assert function.return_types == ["DECIMAL"]
    assert function.parameters
    assert function.parameters[0].name == "P_ID"
