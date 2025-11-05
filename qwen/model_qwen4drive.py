import math, os
from collections import OrderedDict
from typing import Any, List, Optional, Tuple, Union, List

import torch
import torch.distributions as dist
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss
from dataclasses import dataclass

from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import add_start_docstrings, add_start_docstrings_to_model_forward, logging, replace_return_docstrings, ModelOutput
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from accelerate.hooks import remove_hook_from_submodules
# from peft.config import PeftConfig
from safetensors.torch import save_file as safe_save_file
from peft.peft_model import PeftModelForCausalLM
from peft.utils import (
    SAFETENSORS_WEIGHTS_NAME,
    WEIGHTS_NAME,
    get_peft_model_state_dict,
)

from gameformer.predictor import Encoder as GameformerEncoder
from gameformer.predictor import LLMEnhancedGameFormer
from gameformer.predictor_adapter import LLMEnhancedGameFormer_Adapter
from gameformer.predictor_modules import CrossTransformer
from gameformer.train_utils import *

from peft import (  # noqa: E402
    LoraConfig,
    PeftModel,
    prepare_model_for_int8_training,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)

from qwen.model import rotate_half, apply_rotary_pos_emb, repeat_kv, Qwen3Attention, Qwen3DecoderLayer, Qwen3MLP, Qwen3Model, Qwen3PreTrainedModel, Qwen3RMSNorm, Qwen3RotaryEmbedding

logger = logging.getLogger(__name__)

_CONFIG_FOR_DOC = "Qwen3Config"

@dataclass
class BaseModelOutputWithPastDrive(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    loca: Optional[List[Tuple[int]]] = None


@dataclass
class CausalLMOutputWithPastWithModel(CausalLMOutputWithPast):
    loss: Optional[torch.FloatTensor] = None
    llm_loss: Optional[torch.FloatTensor] = None
    llm_regression_loss: Optional[torch.FloatTensor] = None
    llm_multi_head_loss: Optional[torch.FloatTensor] = None
    urban_loss: Optional[torch.FloatTensor] = None
    v_a_loss: Optional[torch.FloatTensor] = None
    neighbour_lane_loss: Optional[torch.FloatTensor] = None
    acc_class_loss: Optional[torch.FloatTensor] = None
    lane_change_loss: Optional[torch.FloatTensor] = None
    traffic_light_loss: Optional[torch.FloatTensor] = None
    gameformer_loss: Optional[torch.FloatTensor] = None
    gmm_loss: Optional[torch.FloatTensor] = None
    gameformer_planner_loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    labels: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    predictions: Optional[Tuple[torch.FloatTensor]] = None
    plan: Optional[Tuple[torch.FloatTensor]] = None
    llm_plan: Optional[Tuple[torch.FloatTensor]] = None



class QwenForCausalLM(Qwen3PreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]
    _keep_in_fp32_modules = ['map_adapter',
                             'waypoints_fc',
                             'waypoints_predictor',
                             'waypoints_output',
                             'map_encoder',
                             'gameformer',
                             'ego_v_a_predictor',
                             'neighbour_lane',
                             'acc_classification',
                             'lane_change',
                             'traffic_light',
                             'feature_adpter']

    _keep_small_lr_modules = [
            'gameformer',
        ]
    adapter_name_list = _keep_in_fp32_modules

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3Model(config)
        self.config = config
        self.vocab_size = config.vocab_size
        self.feature_len = config.feature_len # number of waypoint, default=80
        # self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Add Map adapter layers
        self.map_insize = config.map_insize
        self.map_adapter = nn.Linear(self.map_insize, config.hidden_size, bias=False)

        self.waypoints_predictor = nn.Sequential(nn.Linear(self.model.config.hidden_size, 256),
                                                    nn.ELU(),
                                                    nn.Dropout(0.1),
                                                    nn.Linear(256, self.feature_len*2))

        # regression
        self.ego_v_a_predictor = nn.Sequential(nn.Linear(self.model.config.hidden_size, 256),
                                                    nn.ELU(),
                                                    nn.Dropout(0.1),
                                                    nn.Linear(256, 4))
        # classification
        self.neighbour_lane = nn.Sequential(nn.Linear(self.model.config.hidden_size, 256),
                                                    nn.ELU(),
                                                    nn.Dropout(0.1),
                                                    nn.Linear(256, 2),
                                                    nn.Sigmoid())
        self.acc_classification = nn.Sequential(nn.Linear(self.model.config.hidden_size, 256),
                                                    nn.ELU(),
                                                    nn.Dropout(0.1),
                                                    nn.Linear(256, 3),
                                                    nn.Softmax(dim=-1))
        self.lane_change = nn.Sequential(nn.Linear(self.model.config.hidden_size, 256),
                                                    nn.ELU(),
                                                    nn.Dropout(0.1),
                                                    nn.Linear(256, 1),
                                                    nn.Sigmoid())
        self.traffic_light = nn.Sequential(nn.Linear(self.model.config.hidden_size, 256),
                                                    nn.ELU(),
                                                    nn.Dropout(0.1),
                                                    nn.Linear(256, 4),
                                                    nn.Softmax(dim=-1))
            
        self.use_all_tokens = config.use_all_tokens
        self.adapter_fusion = config.adapter_fusion
        self.llm_inf_step = config.llm_inf_step

        if self.adapter_fusion:
            self.gameformer =  LLMEnhancedGameFormer_Adapter(encoder_layers=3, decoder_levels=2, modalities=6, neighbors=10) # this
        else:
            self.gameformer =  LLMEnhancedGameFormer(encoder_layers=3, decoder_levels=2, modalities=6, neighbors=10)
        self.map_encoder = GameformerEncoder(layers=3)
        self.feature_adpter = nn.Linear(self.model.config.hidden_size, 256)
            
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        try:
            number_weight = config.number_weight
        except:
            number_weight = 1.0
        weighted_mask = torch.ones(config.vocab_size, dtype=torch.float32)
        if number_weight > 1:
            number_tokens = [
                448,
                29900,
                29889,
                29896,
                29906,
                29941,
                29946,
                29945,
                29953,
                29955,
                29947,
                29929,
            ]  # -0.123456789
            weighted_mask[number_tokens] = number_weight
        self.weighted_mask = weighted_mask
        # Initialize weights and apply final processing
        self.post_init()

    def reset_trainable_param(self):
        for name, param in self.named_parameters():
            if any(module_to_keep_in_fp32 in name for module_to_keep_in_fp32 in self._keep_in_fp32_modules):
                param.requires_grad = True
        
        if self.adapter_fusion:
            for name, param in self.gameformer.named_parameters():
                if 'llm_adapt_attention' in name:
                    param.requires_grad = True

        if self.config.enable_lora:
            for name, param in self.model.named_parameters():
                if 'lora' in name:
                    param.requires_grad = True

    def reinit_weights(self):
        init_module_list = [name for name in self.adapter_name_list if hasattr(self, name)]
        for name in init_module_list:
            print(f"Reinit {name} weights")
            for module in getattr(self, name).modules():
                # if isinstance(module, nn.LSTM):
                #     import pdb; pdb.set_trace()
                if hasattr(module, '_reset_parameters'):
                    module._reset_parameters()
                elif hasattr(module, 'reset_parameters'):
                    module.reset_parameters()
                elif hasattr(module, 'flatten_parameters'):
                    module.flatten_parameters()
                # else:
                #     print(f"Module {module} has no reset_parameters or _reset_parameters method")
        
    def resume_from_checkpoint(self ,ckpt_dir, gameformer_ckpt=False):
        if gameformer_ckpt:
            weights = torch.load(ckpt_dir, map_location=torch.device('cpu'))

            self.gameformer.load_state_dict(weights, strict=False)

            processed_weights = OrderedDict()
            for key, value in weights.items():
                if key.startswith("encoder."):
                    new_key = key[len("encoder."):]
                    processed_weights[new_key] = value
            if len(processed_weights) == 0:
                processed_weights = weights
            self.map_encoder.load_state_dict(processed_weights, strict=False)
        # elif lora_ckpt:
        #     weights = torch.load(ckpt_dir)
        #     set_peft_model_state_dict(self, weights)
        #     print('LoRA pretrain weights have been loaded')
        else:
            if os.path.isdir(ckpt_dir):
                ckpt_ls = os.listdir(ckpt_dir)
                for ckpt in ckpt_ls:
                    if '.bin' in ckpt:
                        weights = torch.load(ckpt_dir+'/'+ckpt, map_location=torch.device('cpu'))
                        module = getattr(self, ckpt.split('.')[0], None)
                        if ckpt == 'embed_tokens.bin':
                            self.load_state_dict(weights, strict=False)
                        elif module is None:
                            print("%s could not be loaded successfully"%str(ckpt))
                        else:
                            try:
                                module.load_state_dict(weights, strict=True)
                                module.to(self.model.device)
                            except:
                                print("%s could not be loaded successfully"%str(ckpt))
            else:
                weights = torch.load(ckpt_dir)
                self.gameformer.load_state_dict(weights, strict=True)
        self.map_encoder.to(self.model.device)
        self.to(self.model.device)

    def reload_mapencoder_weights(self):
        self.reinit_weights()
        if self.config.mapEncoder_pretrain_weight is None:
            return
        pretrain_weights = torch.load(self.config.mapEncoder_pretrain_weight, map_location=torch.device('cpu'))
        self.gameformer.load_state_dict(pretrain_weights, strict=False)
        self.gameformer.to(self.model.device)
        processed_weights = OrderedDict()
        for key, value in pretrain_weights.items():
            if key.startswith("encoder."):
                new_key = key[len("encoder."):]
                processed_weights[new_key] = value
        if len(processed_weights) == 0:
            processed_weights = pretrain_weights
        self.map_encoder.load_state_dict(processed_weights, strict=False)
        self.map_encoder.to(self.model.device)

    def cuda(self, *args, **kwargs):
        return nn.Module.cuda(self, *args, **kwargs)

    def to(self, *args, **kwargs):
        return nn.Module.to(self, *args, **kwargs)

    def half(self, *args):
        return nn.Module.half(self)

    def float(self, *args):
        return nn.Module.float(self)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model
    
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        map_feats: Optional[torch.FloatTensor] = None,
        map_masks: Optional[torch.FloatTensor] = None,
        urban_features = None,
        urban_avails = None,
        ego_agent_past: Optional[torch.FloatTensor] = None,
        neighbor_agents_past: Optional[torch.FloatTensor] = None,
        map_lanes: Optional[torch.FloatTensor] = None,
        map_crosswalks: Optional[torch.FloatTensor] = None,
        route_lanes: Optional[torch.FloatTensor] = None,
        ego_future: Optional[torch.FloatTensor] = None,
        neighbors_future: Optional[torch.FloatTensor] = None,
        cur_iter: Optional[torch.LongTensor] = 1,
        ego_v_a: Optional[torch.FloatTensor] = None,
        neighbour_lane: Optional[torch.FloatTensor] = None,
        acc_classification: Optional[torch.FloatTensor] = None,
        lane_change: Optional[torch.FloatTensor] = None,
        traffic_light: Optional[torch.FloatTensor] = None,
        ego_lane_flag: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        inference = False,
    ) -> Union[Tuple, CausalLMOutputWithPastWithModel]:
        # gt for gameformer
        # import ipdb; ipdb.set_trace()
        if not inference:
            ego_future_gt = ego_future
            neighbors_future_gt = neighbors_future
            neighbors_future_valid_gt = torch.ne(neighbors_future_gt[..., :2], 0)

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if map_feats is not None:
            map_feats = map_feats.to(self.map_adapter.weight.dtype)
            map_feats = self.map_adapter(map_feats)
            map_feats = map_feats.to(self.map_adapter.weight.dtype)
        if ego_agent_past is not None:
            assert map_feats is None
            ego_agent_past = ego_agent_past.to(self.map_adapter.weight.dtype)
            neighbor_agents_past = neighbor_agents_past.to(self.map_adapter.weight.dtype)
            map_lanes = map_lanes.to(self.map_adapter.weight.dtype)
            map_crosswalks = map_crosswalks.to(self.map_adapter.weight.dtype)
            route_lanes = route_lanes.to(self.map_adapter.weight.dtype)

            raw_map_vector = {
                'ego_agent_past': ego_agent_past, #[1, 21, 7]
                'neighbor_agents_past': neighbor_agents_past,
                'map_lanes': map_lanes, # [16, 40, 50, 7]
                'map_crosswalks': map_crosswalks,
                'route_lanes': route_lanes, # [16, 10, 50, 3]
            }
            encoder_outputs = self.map_encoder(raw_map_vector)
            map_feats, map_masks = encoder_outputs['encoding'], encoder_outputs['mask']
            if torch.isnan(map_feats).any():
                import pdb; pdb.set_trace()
            map_feats = self.map_adapter(map_feats)
            map_feats = map_feats.to(self.map_adapter.weight.dtype)
        else:
            raise NotImplementedError()
        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        
        outputs, labels, new_inputs_attention_mask, feature_position = self.model(
            input_ids=input_ids,
            labels=labels,
            map_feats=map_feats,
            map_masks=map_masks,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        ego_plan = None
        level_k_outputs = None
        hidden_states = outputs[0]
        if isinstance(cur_iter, int):
            cur_iter = cur_iter
        else:
            cur_iter = getattr(cur_iter, "index", 0)

        # if self.llm_inf_step == -1, always not use llm hidden states
        if self.llm_inf_step == -1:
            hidden_states = hidden_states
        # else, use llm hidden states every llm_inf_step iterations
        else:
            if cur_iter % self.llm_inf_step != 0:
                hidden_states = self.prev_hidden_states
            else:
                self.prev_hidden_states = hidden_states
        
        # use query feature instead of direct hidden_states
        ########
        if self.use_all_tokens:
            pooling_features = hidden_states.mean(dim=1)
            hidden_states = pooling_features
            predicted_feature = self.feature_adpter(pooling_features)
        else:
            hidden_states = hidden_states[:, -1, :]
            predicted_feature = self.feature_adpter(hidden_states)
            
        # loss for llm hidden feature
        predicted_waypoints = self.waypoints_predictor(hidden_states)
        predicted_waypoints = predicted_waypoints.reshape(predicted_waypoints.shape[0], self.feature_len, 2)
        if not inference:
            waypoints_loss = F.smooth_l1_loss(predicted_waypoints, ego_future[..., :2])
            waypoints_loss += F.smooth_l1_loss(predicted_waypoints[:, -1], ego_future[:, -1, :2])

        predicted_ego_v_a = self.ego_v_a_predictor(hidden_states)
        predicted_ego_v_a = predicted_ego_v_a.reshape(predicted_ego_v_a.shape[0], 4)
        if not inference:
            v_a_loss = F.smooth_l1_loss(predicted_ego_v_a, ego_v_a)
        
        predicted_neighbour_lane = self.neighbour_lane(hidden_states)
        predicted_neighbour_lane = predicted_neighbour_lane.reshape(predicted_neighbour_lane.shape[0], 2)
        if not inference:
            neighbour_lane_loss = F.binary_cross_entropy(predicted_neighbour_lane, torch.tensor(neighbour_lane.squeeze(-1), dtype=torch.float32))
        
        pred_acc_classification = self.acc_classification(hidden_states)
        pred_acc_classification = pred_acc_classification.reshape(pred_acc_classification.shape[0], 3)
        if not inference:
            acc_class_loss = F.cross_entropy(pred_acc_classification, torch.tensor(acc_classification, dtype=torch.float32))
        
        pred_lane_change = self.lane_change(hidden_states)
        pred_lane_change = pred_lane_change.reshape(pred_lane_change.shape[0], 1)
        if not inference:
            lane_change_loss = F.binary_cross_entropy(pred_lane_change, torch.tensor(lane_change, dtype=torch.float32))
        
        pred_traffic_light = self.traffic_light(hidden_states)
        pred_traffic_light = pred_traffic_light.reshape(pred_traffic_light.shape[0], 4)
        if not inference:
            traffic_light_loss = F.cross_entropy(pred_traffic_light, torch.tensor(traffic_light, dtype=torch.float32))
        
        if not inference:
            llm_multi_head_loss = v_a_loss + neighbour_lane_loss + acc_class_loss + lane_change_loss + traffic_light_loss
            llm_loss = 0.5*waypoints_loss + 0.5*llm_multi_head_loss
        else:
            llm_loss = None
            waypoints_loss = None
            llm_multi_head_loss = None
            v_a_loss = None
            neighbour_lane_loss = None
            acc_class_loss = None
            lane_change_loss = None
            traffic_light_loss = None
            gameformer_loss = None
            gmm_loss = None
            plan_loss = None
        
        if len(predicted_feature.shape)<3:
            llm_feature = predicted_feature.unsqueeze(1)
        else:
            llm_feature = predicted_feature

        input_t = (raw_map_vector, llm_feature)
        level_k_outputs, ego_plan = self.gameformer(input_t)
        
        if not inference:
            gmm_loss, results = level_k_loss(level_k_outputs, ego_future_gt[..., :2], neighbors_future_gt[:,:self.gameformer.neighbors,:,:2], neighbors_future_valid_gt[:,:self.gameformer.neighbors,...])
            gmm_loss = torch.abs(gmm_loss)
            plan_loss = planning_loss(ego_plan, ego_future_gt[..., :2])
            gameformer_loss = gmm_loss + plan_loss
            loss = gameformer_loss + llm_loss
        
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()
            
        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPastWithModel(
            loss=loss if not inference else None,
            llm_loss=llm_loss,
            llm_regression_loss=waypoints_loss,
            llm_multi_head_loss=llm_multi_head_loss,
            urban_loss=None,
            v_a_loss=v_a_loss,
            neighbour_lane_loss=neighbour_lane_loss,
            acc_class_loss=acc_class_loss,
            lane_change_loss=lane_change_loss,
            traffic_light_loss=traffic_light_loss,
            gameformer_loss=gameformer_loss,
            gmm_loss=gmm_loss,
            gameformer_planner_loss=plan_loss,
            logits=logits,
            labels=labels,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            predictions = level_k_outputs,
            plan = ego_plan,
            llm_plan = predicted_waypoints,
        )

    def save_pretrained(
            self,
            save_directory: str,
            safe_serialization: bool = False,
            selected_adapters: Optional[List[str]] = None,
            **kwargs: Any,
    ):
        r"""
        This function saves the map adapteer, along with the adapter model and the adapter configuration files to a directory, so that it can be
        reloaded using the [`PeftModel.from_pretrained`] class method, and also used by the [`PeftModel.push_to_hub`]
        method.

        Args:
            save_directory (`str`):
                Directory where the adapter model and configuration files will be saved (will be created if it does not
                exist).
            kwargs (additional keyword arguments, *optional*):
                Additional keyword arguments passed along to the `push_to_hub` method.
        """
        if os.path.isfile(save_directory):
            raise ValueError(f"Provided path ({save_directory}) should be a directory, not a file")

        # save map adapter weight
        model_names = kwargs.get("state_dict", None).keys()
        for name in self.adapter_name_list:
            module = getattr(self, name, None)
            if module and any(param.requires_grad for param in module.parameters()):
                if safe_serialization:
                    safe_save_file(
                        module.state_dict(),
                        os.path.join(save_directory, f'{name}.safetensors'),
                        metadata={"format": "pt"},
                    )
                else:
                    torch.save(module.state_dict(), os.path.join(save_directory, f'{name}.bin'))
                print(f"Save {name}")

        # save global dict
        embed_tokens_name = None
        for model_name in model_names:
            if 'embed_tokens' in model_name:
                embed_tokens_name = model_name
                break

        os.makedirs(save_directory, exist_ok=True)

        if embed_tokens_name is None:
            raise ValueError(f"Cannot find embed_tokens in the model state dict.")
        else:
            embed_tokens_weight_dict = dict()
            embed_tokens_weight_dict[embed_tokens_name] = kwargs.get("state_dict", None)[embed_tokens_name]
            if safe_serialization:
                safe_save_file(
                    embed_tokens_weight_dict,
                    os.path.join(save_directory, 'embed_tokens.safetensors'),
                    metadata={"format": "pt"},
                )
            else:
                torch.save(embed_tokens_weight_dict, os.path.join(save_directory, 'embed_tokens.bin'))

    def load_weights(self, model_id):
        if model_id is None:
            print('!!!!  No model id, not loaded at all')
            return
        if self.config.mapEncoder_pretrain_weight is None:
            self.config.mapEncoder_pretrain_weight = os.path.join(model_id, f'map_encoder.bin')
        self.reload_mapencoder_weights()
        for map_encoder_name in self.adapter_name_list:
            # if 'gameformer' in map_encoder_name:
            #     import pdb; pdb.set_trace()
            try:
                loaded_weight = torch.load(os.path.join(model_id, f'{map_encoder_name}.bin'))
                new_weight = OrderedDict()
                for k in loaded_weight:
                    new_weight[f'{map_encoder_name}.{k}'] = loaded_weight[k]
                loaded_weight = new_weight
            except:
                print(f'Error in load {map_encoder_name}')
                continue
            # print(f'Success in load {map_encoder_name}')

            for name, param in self.named_parameters():
                if name in loaded_weight.keys():
                    # if 'motion' in name:
                    #     import pdb; pdb.set_trace()
                    param.data.copy_(loaded_weight[name])
                    del loaded_weight[name]
                    print(f"Load {map_encoder_name} weight {name} from {model_id}")
            
            if len(loaded_weight.keys())!=0:
                for k in loaded_weight.keys():
                    print('%s has not been successfully loaded!!!!!!!!!!!!!'%str(k))

        try:
            loaded_weight = torch.load(os.path.join(model_id, 'embed_tokens.bin'))
        except:
            print(' error in load embed tokens')
            loaded_weight = {}
        for name, param in self.named_parameters():
            if name in loaded_weight.keys():
                param.data.copy_(loaded_weight[name])
                # param.requires_grad = is_trainable
                print(f"Load embed_tokens weight {name} from {model_id}")
                

    def prepare_inputs_for_generation(
        self, input_ids, map_feats, map_masks, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -1].unsqueeze(-1)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "map_feats": map_feats,
                "map_masks": map_masks,
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past


    def resize_token_embeddings(
        self, new_num_tokens: Optional[int] = None, pad_to_multiple_of: Optional[int] = None
    ) -> nn.Embedding:
        """
        Resizes input token embeddings matrix of the model if `new_num_tokens != config.vocab_size`.

        Takes care of tying weights embeddings afterwards if the model class has a `tie_weights()` method.

        Arguments:
            new_num_tokens (`int`, *optional*):
                The number of new tokens in the embedding matrix. Increasing the size will add newly initialized
                vectors at the end. Reducing the size will remove vectors from the end. If not provided or `None`, just
                returns a pointer to the input tokens `torch.nn.Embedding` module of the model without doing anything.
            pad_to_multiple_of (`int`, *optional*):
                If set will pad the embedding matrix to a multiple of the provided value.If `new_num_tokens` is set to
                `None` will just pad the embedding to a multiple of `pad_to_multiple_of`.

                This is especially useful to enable the use of Tensor Cores on NVIDIA hardware with compute capability
                `>= 7.5` (Volta), or on TPUs which benefit from having sequence lengths be a multiple of 128. For more
                details about this, or help on choosing the correct value for resizing, refer to this guide:
                https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#requirements-tc

        Return:
            `torch.nn.Embedding`: Pointer to the input tokens Embeddings Module of the model.
        """
        model_embeds = self._resize_token_embeddings(new_num_tokens, pad_to_multiple_of)
        if new_num_tokens is None and pad_to_multiple_of is None:
            return model_embeds

        # Update base model and current model config
        self.config.vocab_size = model_embeds.weight.shape[0]
        self.vocab_size = model_embeds.weight.shape[0]
        
        # Resize label weight
        if hasattr(self, "weighted_mask"):
            try:
                number_weight = self.config.number_weight
            except:
                number_weight = 1.0
            weighted_mask = torch.ones(self.config.vocab_size, dtype=torch.float32)
            if number_weight > 1:
                number_tokens = [
                    448,
                    29900,
                    29889,
                    29896,
                    29906,
                    29941,
                    29946,
                    29945,
                    29953,
                    29955,
                    29947,
                    29929,
                ]  # -0.123456789
                weighted_mask[number_tokens] = number_weight
            self.weighted_mask = weighted_mask

        # Tie weights again if needed
        self.tie_weights()

        return model_embeds
    


class ModelWithLoRA(PeftModelForCausalLM):
    def __init__(self, model, peft_config, num_vector_tokens=64):
        super().__init__(model, peft_config)
        self.num_vector_tokens = num_vector_tokens
        self.to(model.device)


    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPastWithModel]:

        outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )
        # loss = outputs.loss

        # return {"loss": loss}
        return outputs
    
    def resume_lora_from_checkpoint(self, ckpt_path):
        weights = torch.load(ckpt_path)
        set_peft_model_state_dict(self, weights)
        print('LoRA pretrain weights have been loaded')


    def load_weights(self, model_id):
        if model_id is None:
            print('!!!!  No model id, not loaded at all')
            return
        lora_ckpt = os.path.join(model_id, "adapter_model.bin")
        lora_weights = torch.load(lora_ckpt)
        set_peft_model_state_dict(self, lora_weights)
        print('LoRA weights have been loaded')

        global_ckpt_ = [dir_path for dir_path in os.listdir(model_id) if 'global' in dir_path][0]
        global_ckpt_ = os.path.join(model_id, global_ckpt_)
        model_states = [dir_path for dir_path in os.listdir(global_ckpt_) if 'model' in dir_path][0]
        model_ckpt_ = os.path.join(global_ckpt_, model_states)
        model_weights = torch.load(model_ckpt_)['module']
        for name, param in self.named_parameters():
                if name in model_weights.keys():
                    param.data.copy_(model_weights[name])
                    del model_weights[name]
                    print(f"Load {name} weight from {model_ckpt_}")

        if len(model_weights.keys())!=0:
                for k in model_weights.keys():
                    print('%s has not been successfully loaded!!!!!!!!!!!!!'%str(k))
        self.to(self.model.device)


        
