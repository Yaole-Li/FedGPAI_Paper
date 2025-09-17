import numpy as np
from lib.datasets.air.data_processor import data_processing_air

def data_loader(args):
    """
    Simplified data loader that only supports Air dataset
    
    Args:
        args: Object containing dataset name and other configuration parameters

    Returns:
        X, Y: Feature and label data organized as dictionaries, one key per client
    """
    if args.dataset == "Air":
        X, Y = data_processing_air(args)
    else:
        raise ValueError(f"Simplified version only supports Air dataset, current dataset: {args.dataset}")
    
    return X, Y
