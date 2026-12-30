from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa

if TYPE_CHECKING:
    import ibis.expr.datatypes as dt
    import ibis.expr.schema as sch


try:
    from ibis.formats.pandas import PandasData
except ModuleNotFoundError:
    pass
else:

    class DuckDBPandasData(PandasData):
        @staticmethod
        def convert_Array(s, dtype, pandas_type):
            return s.replace(float("nan"), None)


def _result_type(native: pa.DataType, target: pa.DataType) -> pa.DataType:
    """Return the type to give a result that DuckDB returns as `native`.

    That is `target`, the Arrow type of the ibis type, except where casting to it
    could fail: pyarrow can't cast intervals or unions, and a decimal with more
    decimal places than `target`, as in some decimal products, would lose digits.
    Those keep DuckDB's type, also inside lists, structs and maps.
    """
    if pa.types.is_union(native) or native == pa.month_day_nano_interval():
        return native
    if pa.types.is_decimal(native) and pa.types.is_decimal(target):
        return native if native.scale > target.scale else target

    def child(native_field, target_field):
        type_ = _result_type(native_field.type, target_field.type)
        return target_field.with_type(type_)

    if pa.types.is_struct(target):
        return pa.struct(list(map(child, native, target)))
    if pa.types.is_map(target):
        return pa.map_(
            child(native.key_field, target.key_field),
            child(native.item_field, target.item_field),
        )
    if pa.types.is_list(target) or pa.types.is_fixed_size_list(target):
        size = getattr(target, "list_size", -1)
        return pa.list_(child(native.value_field, target.value_field), size)
    return target


try:
    from ibis.formats.pyarrow import PyArrowData, PyArrowSchema, PyArrowType
except ModuleNotFoundError:
    pass
else:

    class DuckDBPyArrowData(PyArrowData):
        """Convert DuckDB's Arrow results to the types of an ibis schema.

        `to_pyarrow` and `to_pyarrow_batches` both convert with this class, so
        they return the same types.
        """

        @classmethod
        def result_schema(cls, native: pa.Schema, schema: sch.Schema) -> pa.Schema:
            """Return the schema to give a result that DuckDB returns as `native`."""
            fields = PyArrowSchema.from_ibis(schema)
            # columns are converted by position, and a result can have more than the
            # schema, which keeps one of two columns with the same name
            if native.names != fields.names:
                raise ValueError(
                    f"Result has columns {native.names}, expected {fields.names}"
                )
            return pa.schema(
                [
                    field.with_type(_result_type(native_field.type, field.type))
                    for native_field, field in zip(native, fields)
                ]
            )

        @classmethod
        def convert_scalar(cls, scalar: pa.Scalar, dtype: dt.DataType) -> pa.Scalar:
            if dtype.is_null():
                return pa.scalar(None)
            if scalar.type == _result_type(scalar.type, PyArrowType.from_ibis(dtype)):
                return scalar
            return super().convert_scalar(scalar, dtype)

        @classmethod
        def convert_column(cls, column: pa.Array, dtype: dt.DataType) -> pa.Array:
            if dtype.is_null():
                return pa.nulls(len(column))
            type_ = _result_type(column.type, PyArrowType.from_ibis(dtype))
            return column if column.type == type_ else column.cast(type_)

        @classmethod
        def convert_table(cls, table: pa.Table, schema: sch.Schema) -> pa.Table:
            """Convert a table or a record batch."""
            desired_schema = cls.result_schema(table.schema, schema)
            if table.schema == desired_schema:
                return table
            columns = list(map(cls.convert_column, table.columns, schema.types))
            return type(table).from_arrays(columns, schema=desired_schema)
