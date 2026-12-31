"""Import plugin declarations and attach their hooks and tools at startup."""

import sys
from collections import Counter
from collections.abc import Mapping
from functools import partial, update_wrapper
from importlib import import_module, invalidate_caches
from os import walk
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from arancio.core.hooks.base import Hook
from arancio.core.hooks.manager import HookManager
from arancio.core.messages.base import ErrorMessage, Message, WarningMessage
from arancio.core.permissions.types import PermissionCategory
from arancio.core.plugins.base import Plugin
from arancio.core.plugins.constants import (
    PLUGIN_DISCOVERY_DIRECTORIES,
    PLUGIN_MODULE_SUFFIXES,
    PLUGIN_PACKAGE_ROOT,
    PLUGIN_PERMISSION_CATEGORY_PREFIX,
)
from arancio.core.plugins.registry import PLUGIN_REGISTRY, REGISTRATION_MESSAGES
from arancio.core.plugins.tools import PluginTool
from arancio.core.tools.definition import ToolDefinition
from arancio.core.tools.manager import ToolManager


class PluginManager:
    """Load the shared registry and attach enabled plugins to core.

    Decorators own registration, including classes imported from helpers. Each
    plugin enabled in settings and without a name conflict is constructed once. Its
    hooks are attached to the hook manager and its tools are registered with the
    tool manager. Disabled or unconfigured plugins and constructor failures remain
    in the registry with no instance. A failing hook method is disabled across its
    events without stopping sibling methods. The root is never created by the
    manager.

    Attributes:
        registry: the shared list filled by plugin decorators.
        _hook_manager: the shared hook manager plugins are attached to.
        _tool_manager: the tool manager plugin tool definitions are added to.
        _disabled: instance/function pairs disabled after a hook failure.
    """

    def __init__(self, hook_manager: HookManager, tool_manager: ToolManager) -> None:
        """Keep the shared registry and the managers to attach it to.

        Args:
            hook_manager: the hook manager receiving bound plugin methods.
            tool_manager: the tool manager receiving plugin tool definitions.
        """
        self.registry: list[Plugin] = PLUGIN_REGISTRY
        self._hook_manager: HookManager = hook_manager
        self._tool_manager: ToolManager = tool_manager
        self._disabled: set[tuple[int, Callable]] = set()

    def __repr__(self) -> str:
        """Return a developer-friendly representation of the manager.

        Returns:
            The class name followed by the discovery roots.
        """
        directories: str = ", ".join(map(str, PLUGIN_DISCOVERY_DIRECTORIES))
        return f"{type(self).__name__}({directories})"

    def load(self, enabled: Mapping[str, bool]) -> list[Message]:
        """Discover modules, construct enabled plugins and attach their declarations.

        External modules run their top-level code before settings are applied.
        Only plugins enabled in ``enabled`` are constructed. Plugins without a
        settings entry are reported with a warning. Disabled plugins are skipped
        silently. Metadata errors skip only their class. Import failures discard
        that import's declarations and cached plugin modules. Previously imported
        modules and constructed instances are reused on subsequent calls.

        Args:
            enabled: lowercase plugin names mapped to whether settings enable them.

        Returns:
            Startup errors and warnings, including decorator diagnostics.
        """
        messages: list[Message] = []
        module_names = self.__discover_modules()
        if module_names:
            package = sys.modules.get(PLUGIN_PACKAGE_ROOT)
            if package is None:
                package = ModuleType(PLUGIN_PACKAGE_ROOT)
                sys.modules[PLUGIN_PACKAGE_ROOT] = package
            package.__path__ = [str(root) for root in PLUGIN_DISCOVERY_DIRECTORIES]
            invalidate_caches()
            for module_name in module_names:
                messages.extend(self._import_module(module_name))
        # collect decorator diagnostics after discovery imports
        messages.extend(REGISTRATION_MESSAGES)
        REGISTRATION_MESSAGES.clear()

        selected: list[Plugin] = []
        for plugin in self.registry:
            if plugin.instance is not None:
                continue
            state = enabled.get(plugin.name.lower())
            if state is None:
                messages.append(
                    WarningMessage(
                        content=(
                            f"{plugin.location}: plugin {plugin.name!r} has no "
                            "entry in the plugins settings; not loaded."
                        )
                    )
                )
            elif state:
                selected.append(plugin)

        # detect all conflicting enabled names before constructing any plugin
        name_counts = Counter(plugin.name.upper() for plugin in selected)
        for plugin in selected:
            if name_counts[plugin.name.upper()] > 1:
                messages.append(
                    ErrorMessage(
                        content=(
                            f"{plugin.location}: duplicate plugin name "
                            f"{plugin.name!r}; "
                            "all plugins with this name are ignored."
                        )
                    )
                )
                continue
            try:
                plugin.instance = plugin.plugin_cls()
            except Exception as exc:
                messages.append(
                    ErrorMessage(
                        content=f"{plugin.location}: cannot be constructed: {exc}"
                    )
                )
                continue
            # bind hooks and tools to the same plugin instance
            plugin.hooks = [
                (method.__get__(plugin.instance, plugin.plugin_cls), hooks)
                for method, hooks in plugin.hooks
            ]
            for tool_class in plugin.tools:
                tool_class._execute = tool_class._execute.__get__(
                    plugin.instance, plugin.plugin_cls
                )
            # register each declaration; an invalid tool does not block the rest
            for method, hooks in plugin.hooks:
                for hook in hooks:
                    self.__register_hook(plugin, method, hook)
            for tool_class in plugin.tools:
                error = self.__register_tool(plugin, tool_class)
                if error is not None:
                    messages.append(error)
        return messages

    def __discover_modules(self) -> list[str]:
        """Return sorted import names for modules under the discovery roots."""
        module_names: set[str] = set()
        for root in PLUGIN_DISCOVERY_DIRECTORIES:
            resolved_directories: dict[Path, Path] = {}
            for dirpath, directories, filenames in walk(root, followlinks=True):
                directory = Path(dirpath)
                resolved_directory = directory.resolve()
                # allow linked folders while pruning cycles back to ancestors
                if any(
                    resolved_directories.get(parent) == resolved_directory
                    for parent in directory.parents
                ):
                    directories.clear()
                    continue
                resolved_directories[directory] = resolved_directory
                directories[:] = [
                    name
                    for name in directories
                    if not name.startswith((".", "_")) and "." not in name
                ]
                package_parts = directory.relative_to(root).parts
                for filename in filenames:
                    file = Path(filename)
                    if file.suffix not in PLUGIN_MODULE_SUFFIXES or "." in file.stem:
                        continue
                    module_parts = package_parts
                    if file.stem != "__init__":
                        module_parts += (file.stem,)
                    if module_parts:
                        module_names.add(".".join((PLUGIN_PACKAGE_ROOT, *module_parts)))
        return sorted(module_names)

    def _import_module(self, module_name: str) -> list[Message]:
        """Import a discovered module and roll back a failed import.

        Args:
            module_name: the fully qualified name under the external plugin namespace.

        Returns:
            An import error, or an empty list for a successful or cached import.
        """
        if module_name in sys.modules:
            return []
        registry_start = len(self.registry)
        messages_start = len(REGISTRATION_MESSAGES)
        previous_modules = set(sys.modules)
        try:
            import_module(module_name)
        except (Exception, SystemExit) as exc:
            del self.registry[registry_start:]
            del REGISTRATION_MESSAGES[messages_start:]
            # remove helpers too, so retrying imports runs their decorators again
            added_modules = set(sys.modules) - previous_modules
            for name in sorted(added_modules, key=len, reverse=True):
                if name != PLUGIN_PACKAGE_ROOT and not name.startswith(
                    f"{PLUGIN_PACKAGE_ROOT}."
                ):
                    continue
                removed = sys.modules.pop(name, None)
                parent_name, _, child_name = name.rpartition(".")
                parent = sys.modules.get(parent_name)
                if (
                    removed is not None
                    and parent is not None
                    and getattr(parent, child_name, None) is removed
                ):
                    delattr(parent, child_name)
            return [ErrorMessage(content=f"{module_name}: failed to import: {exc}")]
        return []

    def __register_hook(self, plugin: Plugin, method: Callable, hook: Hook) -> None:
        """Attach a bound plugin method to one hook.

        Args:
            plugin: the record owning the method.
            method: the method bound to the plugin instance.
            hook: the event to attach the method to.
        """
        guarded = partial(self.__guard_hook, plugin, method, hook)
        update_wrapper(guarded, method)
        self._hook_manager.register(hook, guarded)

    def __register_tool(
        self, plugin: Plugin, tool_class: type[PluginTool]
    ) -> ErrorMessage | None:
        """Register one plugin tool, or report why it cannot be registered.

        Args:
            plugin: the record owning the tool.
            tool_class: the generated tool class bound to the plugin instance.

        Returns:
            An error for an unknown category or duplicate name, otherwise ``None``.
        """
        if tool_class.permission_category == "CUSTOM":
            permission_category = PermissionCategory.get_or_create(
                f"{PLUGIN_PERMISSION_CATEGORY_PREFIX}{plugin.name}"
            )
        else:
            permission_category = PermissionCategory.get(tool_class.permission_category)
            if permission_category is None:
                return ErrorMessage(
                    content=(
                        f"{plugin.location}: tool {tool_class.tool_name!r} "
                        "names unknown permission category "
                        f"{tool_class.permission_category!r}; tool ignored."
                    )
                )
        try:
            self._tool_manager.register_definition(
                ToolDefinition(
                    name=tool_class.__name__,
                    permission_category=permission_category,
                    factory=tool_class,
                )
            )
        except ValueError as exc:
            return ErrorMessage(content=f"{plugin.location}: {exc} Tool ignored.")
        return None

    def __guard_hook(
        self, plugin: Plugin, method: Callable, hook: Hook, **arguments: Any
    ) -> Message | None:
        """Run a bound method, reporting and disabling it after its first failure.

        Args:
            plugin: the record used to identify the plugin in errors.
            method: the method already bound to the plugin instance.
            hook: the event used to identify a failing dispatch.
            **arguments: named arguments injected by the hook manager.

        Returns:
            The method's result, or one error when it first fails.
        """
        key = (id(plugin.instance), method.__func__)
        if key in self._disabled:
            return
        try:
            return method(**arguments)
        except Exception as exc:
            self._disabled.add(key)
            return ErrorMessage(
                content=(
                    f"Plugin {plugin.name!r} failed on {hook.value} in "
                    f"{method.__name__}; method disabled: {exc}"
                )
            )
