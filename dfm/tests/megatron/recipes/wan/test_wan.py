from dfm.src.megatron.recipes.wan.wan import model_config

def test_model_config_passes_virtual_pipeline_parallelism():
    cfg = model_config(virtual_pipeline_parallelism=4)
    assert cfg.virtual_pipeline_model_parallel_size == 4

def test_model_config_passes_none_virtual_pipeline_parallelism():
    cfg = model_config(virtual_pipeline_parallelism=None)
    assert cfg.virtual_pipeline_model_parallel_size is None

def test_model_config_virtual_pipeline_parallelism_default():
    cfg = model_config()
    assert cfg.virtual_pipeline_model_parallel_size == 1
