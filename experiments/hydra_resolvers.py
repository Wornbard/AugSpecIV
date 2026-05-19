from omegaconf import OmegaConf, ListConfig
import logging
log = logging.getLogger(__name__)


def list_to_str_resolver(data_list: list) -> str:
    """Converts a list of items to a single string joined by underscores."""
    return "_".join(map(str, data_list))


def register_custom_resolvers():
    """Registers all custom OmegaConf resolvers."""
    if not OmegaConf.has_resolver("list_to_str_resolver"):
        OmegaConf.register_new_resolver("list_to_str_resolver", list_to_str_resolver)
        log.debug("Registered 'join_us' custom resolver.")

# Call the registration function immediately when this module is imported
# register_custom_resolvers()