import os
import logging
import logging.config
import yaml

def setup_logging(logging_config_path: str = "d:/Projects/Urban-Disaster-Response-Digital-Twin/configs/logging.yaml") -> None:
    """Sets up project-wide logging using configs/logging.yaml."""
    if os.path.exists(logging_config_path):
        with open(logging_config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Ensure log directory for rotating file handler exists
        log_file = config.get("handlers", {}).get("file", {}).get("filename")
        if log_file:
            log_dir = os.path.dirname(log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
                
        logging.config.dictConfig(config)
    else:
        # Fallback to basic configuration if file is missing
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        logging.warning("Logging configuration file not found at %s. Used basic config.", logging_config_path)

# Automatically initialize logging when importing this module
setup_logging()
logger = logging.getLogger("disaster_twin")
