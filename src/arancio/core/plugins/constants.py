"""Path and import-name constants for the plugin system."""

from arancio.core.constants import ARANCIO_DEFAULT_DIR

PLUGINS_FOLDER_PATH = ARANCIO_DEFAULT_DIR / "plugins"
PLUGIN_MODULE_SUFFIXES = (".py", ".pyc")
PLUGIN_DISCOVERY_DIRECTORIES = (PLUGINS_FOLDER_PATH,)

# synthetic package every plugin module is imported under, so a plugin's own
# modules are reachable by relative import without touching sys.path
PLUGIN_PACKAGE_ROOT = "arancio_plugins"

# prefix of the permission category created for a plugin's CUSTOM tools
PLUGIN_PERMISSION_CATEGORY_PREFIX = "PLUGIN:"
