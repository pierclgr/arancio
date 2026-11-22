"""Plugin tool metadata and execution."""

from pathlib import Path
from typing import Callable, ClassVar

from dynamic_markdown.types.files.base import DynamicMarkdownFile

from arancio.core.builders.tool_input_schemas.base import InputSchemaBuilder
from arancio.core.parsers.tool_results.plugin import PluginToolResultParser
from arancio.core.tools.base import Tool


class PluginTool(Tool):
    """A tool synthesized from one @tool-decorated plugin method.

    The description comes from inline text or a dynamic Markdown file specified by the
    tool decorator. The plugin decorator creates a subclass
    per tool method with :meth:`create_class`, storing metadata directly as class
    attributes. The manager binds the method to the owning plugin instance, then
    registers the class as a tool definition with the tool manager, which builds it
    like any built-in tool; the tool runs, and its input schema is derived from, the
    bound method through :meth:`_execute`. The shared :meth:`_call` is inherited
    from :class:`Tool`. Its exposed name is
    ``<plugin_name>-<tool_name>``, using the decorator's name (defaulting to the
    class name) and the method name or tool override. Dictionary results keep their
    raw content and are displayed as JSON by
    :class:`~arancio.core.parsers.tool_results.plugin.PluginToolResultParser`.

    Attributes:
        tool_name: the tool portion of the full name, defaulting to the method name.
        permission_category: the uppercased permission category, defaulting to PLUGIN.
        _description: inline description text or the path to a dynamic Markdown file.
    """

    _result_parser = PluginToolResultParser
    tool_name: ClassVar[str]
    permission_category: ClassVar[str] = "PLUGIN"
    _description: ClassVar[str | Path]

    @classmethod
    def create_class(
        cls,
        plugin_name: str,
        method: Callable,
        *,
        name: str,
        description: str | Path,
        permission_category: str,
    ) -> type["PluginTool"]:
        """Create a new tool subclass for one @tool-decorated method.

        It creates a class only: it builds no tool object and registers
        nothing. The schema is derived from ``method`` right away, so a method that
        cannot be described or declares the reserved ``description`` argument fails
        here with the shared builder's ``ValueError`` instead of when the tool is built.

        Args:
            plugin_name: the owning plugin's name, used as the tool-name prefix.
            method: the original function, bound by the manager after construction.
            name: the tool portion of the exposed name.
            description: inline description text or the path to a dynamic Markdown file.
            permission_category: the uppercased permission category.

        Returns:
            A fresh tool subclass named from ``plugin_name`` and ``name``.
        """
        tool_class: type[PluginTool] = type(
            f"{plugin_name}-{name}",
            (cls,),
            {
                "tool_name": name,
                "permission_category": permission_category,
                "_execute": method,
                "_description": description,
            },
        )
        # validate before registering or constructing the tool
        InputSchemaBuilder.build(tool_class)
        return tool_class

    def _load_description(self) -> str:
        """Return inline text or expand the description file for this tool.

        Returns:
            The inline or expanded description declared by the decorator.
        """
        if isinstance(self._description, Path):
            return DynamicMarkdownFile(self._description, tool=self).content
        return self._description
