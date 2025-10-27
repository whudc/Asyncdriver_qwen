import hydra


CONFIG_PATH = './nuplan/planning/script/config/nuboard'
CONFIG_NAME = 'default_nuboard'

hydra.core.global_hydra.GlobalHydra.instance().clear()
hydra.initialize(config_path=CONFIG_PATH)  

cfg = hydra.compose(config_name=CONFIG_NAME, overrides=[
    'scenario_builder=nuplan_challenge',
    f'simulation_path=["/data/DC/AsyncDriver/simulation_save_root_path/simulation/asyncdriver_exp/stationary_in_traffic/llama4drive_experiment/closed_loop_reactive_agents/2025.10.23.21.19.53"]'

])

from nuplan.planning.script.run_nuboard import main
main(cfg)