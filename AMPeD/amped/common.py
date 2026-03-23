import os
from datetime import datetime
from typing import Callable, TypedDict, Any, NotRequired

ParametersDict = dict[str, int | float]
CalculateFunction = Callable[[ParametersDict], int | float]


class LookupConfig(TypedDict):
    lookup_table_name: str
    lookup_table_row: str


class ParameterType(TypedDict):
    value: Any
    calculated: NotRequired[bool]
    from_lookup_table: NotRequired[bool]
    lookup_name: NotRequired[str]
    description: NotRequired[str]


class ParameterCategory(TypedDict):
    lookup_config: NotRequired[LookupConfig]
    parameters: dict[str, ParameterType]


ConfigType = dict[str, ParameterCategory]

LookupTablesType = dict[str, dict[str, dict[str, int | float | str]]]

CALC = "calculated"
USER = "user_input"


def value(select: str, user_input, calculated=None) -> int | float:
    """Selects between a calculated or a user supplied value."""

    if select == CALC:
        return calculated
    elif select == USER:
        return user_input
    else:
        raise Exception(f"Invalid value type {select}! Must be either '{CALC}' or '{USER}'!")


def time_prefix():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_"


def save_as(filename: str, content: str, encoding: str | None = None):
    if not os.path.isdir("output_files"):
        os.mkdir("output_files")
    open(f"output_files/{time_prefix()}{filename}", "w", encoding=encoding).write(content)
