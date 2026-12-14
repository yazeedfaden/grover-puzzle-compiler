"""qcc: compiling small integer puzzles into Grover search circuits."""

from .compiler import compile_program
from .errors import Diagnostic, ParseError, QccError, ResourceLimitError, Span, TypeCheckError
from .interpreter import evaluate, solutions
from .ir import build_graph
from .language.checker import CheckedProgram, check
from .language.parser import parse, parse_file
from .oracle import build_oracle
from .passes.options import LEVELS, CompileOptions
from .search import build_search, sample_search, simulate_search, unknown_count_search
from .verify import verify_program

__version__ = "1.0"

__all__ = [
    "CheckedProgram",
    "CompileOptions",
    "Diagnostic",
    "LEVELS",
    "ParseError",
    "QccError",
    "ResourceLimitError",
    "Span",
    "TypeCheckError",
    "build_graph",
    "build_oracle",
    "build_search",
    "check",
    "compile_program",
    "evaluate",
    "parse",
    "parse_file",
    "sample_search",
    "simulate_search",
    "solutions",
    "unknown_count_search",
    "verify_program",
]
