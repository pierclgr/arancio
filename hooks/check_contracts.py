"""Check that tests and contracts match, before a push.

Every test names an existing contract with ``@pytest.mark.contract("ID")``, and
every contract in ``CONTRACTS.md`` has from 1 to 3 test functions.

Usage: ``python hooks/check_contracts.py <tests directory>``
"""

import ast
import re
import sys
from collections import Counter
from pathlib import Path

MAX_TESTS_PER_CONTRACT: int = 3
CONTRACT_PATTERN: re.Pattern[str] = re.compile(r"^- \*\*([A-Z]+-\d+)\*\*:", re.M)


def find_contract_ids(test: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Read the contract IDs that a test declares.

    Args:
        test: the parsed test function.

    Returns:
        The ID of each ``pytest.mark.contract`` decorator.
    """
    return [
        ast.literal_eval(decorator.args[0])
        for decorator in test.decorator_list
        if isinstance(decorator, ast.Call)
        and ast.unparse(decorator.func) == "pytest.mark.contract"
        and decorator.args
    ]


def check_contracts(tests_directory: Path) -> list[str]:
    """Compare the contracts with the tests.

    Args:
        tests_directory: the folder with ``CONTRACTS.md`` and the test files.

    Returns:
        One message for each broken rule.
    """
    contracts_text = (tests_directory / "CONTRACTS.md").read_text(encoding="utf-8")
    contract_ids = CONTRACT_PATTERN.findall(contracts_text)
    if not contract_ids:
        return ["CONTRACTS.md has no contracts"]

    errors: list[str] = []
    test_counts: Counter[str] = Counter()
    for path in sorted(tests_directory.rglob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not node.name.startswith("test_"):
                continue
            location = f"{path.name}:{node.lineno} {node.name}"
            declared_ids = find_contract_ids(node)
            if not declared_ids:
                errors.append(f"{location} has no contract")
            for contract_id in declared_ids:
                if contract_id not in contract_ids:
                    errors.append(f"{location} names unknown contract {contract_id}")
                test_counts[contract_id] += 1

    for contract_id, definitions in Counter(contract_ids).items():
        if definitions > 1:
            errors.append(f"{contract_id} is defined {definitions} times")
        count = test_counts[contract_id]
        if count == 0:
            errors.append(f"{contract_id} has no test")
        if count > MAX_TESTS_PER_CONTRACT:
            errors.append(
                f"{contract_id} has {count} tests, max {MAX_TESTS_PER_CONTRACT}"
            )
    return errors


if __name__ == "__main__":
    contract_errors = check_contracts(Path(sys.argv[1]))
    for error in contract_errors:
        print(f"check_contracts: {error}", file=sys.stderr)
    sys.exit(1 if contract_errors else 0)
