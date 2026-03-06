# In my_project/optimizers/fisher_optim_wrapper.py

from typing import Dict, List, Optional, Tuple
import torch
import re
import operator
import logging
from mmengine.model import BaseModel
from mmengine.optim import OptimWrapper
from mmengine.registry import OPTIM_WRAPPERS
from mmengine.runner import Runner
from mmengine.logging import print_log

@OPTIM_WRAPPERS.register_module()
class FisherAdapterOptimWrapper(OptimWrapper):
    """
    An optimizer wrapper that masks gradients based on Fisher information
    approximated by gradient magnitude before the optimizer step.
    """
    def __init__(self,
                 grad_type: str = 'square',
                 update_interval: int = 3000,
                 num_samples = 100,
                 num_adapters = 18,
                 keys = [['lora', 'qkv.bias'], ['adapter1'], ['adapter2', 'adapter3'] ], 
                 component_names: List[str] = ['LoRA/Bias', 'Adapter', "Frequency"], 
                 **kwargs):
        """
        Args:
            optimizer (Dict): The configuration for the raw optimizer.
            keep_ratio (float): The ratio of backbone parameters to keep.
            grad_type (str): 'square' or 'absolute' for importance calculation.
            mask_update_interval (int): How often to recalculate the mask.
            **kwargs: Other arguments for the parent OptimWrapper (e.g., clip_grad).
        """
        super().__init__(**kwargs)
        self.grad_type = grad_type
        self.update_interval = update_interval
        self.num_samples = num_samples
        self.num_adapters = num_adapters
        self.keys = keys
        self.component_names = component_names 
        self.params_count = []
        self.ranking_mode = "relative"
        if len(self.component_names) != len(self.keys):
             raise ValueError("Length of `component_names` must match length of `keys`.")
         
        self.importance_stats: Dict[Tuple[int, int], Dict[str, float]] = {}
        self.evaluate_counter = 0
        self.is_evaluate =True
        self.current_iter = 0
        self.warm_up_step = update_interval
        if self.warm_up_step > 0:
            self.warm_up = True
        else:
            self.warm_up = False
        
    def _get_component_info(self, name: str) -> Optional[Tuple[int, int]]:
        """Parses parameter name to find layer index and component type index."""
        # Extract layer index using regex (assuming 'blocks.N.' pattern)
        match = re.search(r'blocks\.(\d+)\.', name)
        if not match:
            return None # Not part of a standard block layer we track
        layer_idx = int(match.group(1))

        # Determine component type index based on keywords
        for type_idx, keywords in enumerate(self.keys):
            if any(k in name for k in keywords):
                return layer_idx, type_idx
        
        return None # Parameter doesn't belong to any tracked component
        
    def accumulate_importance(self):
        """Calculates and accumulates importance scores and counts for one iteration."""
        
        grad_method = torch.square if self.grad_type == 'square' else torch.abs

        for fish_params in self.optimizer.param_groups:
            for param, name in zip(fish_params['params'], fish_params['names']):
                if param.grad is not None and 'backbone' in name:
                    component_info = self._get_component_info(name)
                    if component_info:
                        layer_idx, component_type_idx = component_info
                        component_key = (layer_idx, component_type_idx)
                        
                        # Ensure the entry exists
                        if component_key not in self.importance_stats:
                            self.importance_stats[component_key] = {'score': 0.0, 'count': 0}

                        score = grad_method(param.grad.data).sum().item()
                        count = param.grad.data.numel() # Number of elements in this specific parameter
                        
                        self.importance_stats[component_key]['score'] += score
                        self.importance_stats[component_key]['count'] += count
                        

    def evaluate_adapter(self):
        
        if not self.importance_stats:
            print_log("No importance scores accumulated. Keeping current trainable status.", 
                      logger='current', level=logging.WARNING)
            return
        
        # --- 1. Calculate Average Importance ---
        average_importances = [] # List of (avg_score, layer_idx, component_type_idx)
        
        for component_key, stats in self.importance_stats.items():
            layer_idx, type_idx = component_key
            score = stats['score']
            count = stats['count']
            if count > 0:
                # Normalize score by num_samples and count for fair comparison
                average_score = (score / self.num_samples) / count 
                average_importances.append((average_score, layer_idx, type_idx))
            else:
                 average_importances.append((0.0, layer_idx, type_idx)) # Handle case with no params counted

        final_scores_list =[]
        if 'relative' in self.ranking_mode:
            # --- 2a. Relative (Proportional) Ranking Logic ---
            print_log("Using RELATIVE (proportional) ranking mode.", logger='current')
            
            scores_by_type: Dict[int, List[Tuple[float, int]]] = {} 
            totals_by_type: Dict[int, float] = {} 
            scores_by_layer: Dict[int, List[Tuple[float, int]]] = {} 
            
            
            for avg_score, layer_idx, type_idx in average_importances:
                      
                
                if type_idx not in scores_by_type:
                    scores_by_type[type_idx] = []
                    totals_by_type[type_idx] = 0.0
                scores_by_type[type_idx].append((avg_score, layer_idx))
                totals_by_type[type_idx] += avg_score

            for type_idx, components in scores_by_type.items():
                total_score_for_type = totals_by_type.get(type_idx, 0.0)
                
                if total_score_for_type > 0:
                    for avg_score, layer_idx in components:
                        proportional_score = avg_score  / total_score_for_type
                        final_scores_list.append((proportional_score, layer_idx, type_idx))
                        
                        if layer_idx not in scores_by_layer:
                            scores_by_layer[layer_idx] = []
                        scores_by_layer[layer_idx].append((proportional_score, type_idx))   
                        
                else:
                    # Assign 0 proportion if total is 0
                    for avg_score, layer_idx in components:
                        final_scores_list.append((0.0, layer_idx, type_idx))

    
        else: # self.ranking_mode == 'absolute'
            # --- 2b. Absolute (Original) Ranking Logic ---
            final_scores_list = average_importances

        # --- 3. Global Ranking ---
        final_scores_list.sort(key=operator.itemgetter(0), reverse=True)

        # --- 3. Identify Top K Winners ---
        winners = set() 
        total_components = len(final_scores_list)
        

        filtered_list = []
        layers = []
        for item in final_scores_list:
            score, layer_idx, type_idx = item
            if layer_idx not in layers:
                layers.append(layer_idx)
                filtered_list.append(item)
        final_scores_list = filtered_list
        
        # Adjust K if needed
        k = min(self.num_adapters, total_components) 
        if self.num_adapters > total_components:
            print_log(f"Warning: Requested num_adapters ({self.num_adapters}) > "
                      f"total components ({total_components}). Selecting all.", 
                      logger='current', level=logging.WARNING)

        log_msg = "Activated Components:\n"
        details_to_log = []
        for score, layer_idx, type_idx in sorted(final_scores_list[:k], key=operator.itemgetter(1)):
            winners.add((layer_idx, type_idx))
            component_name = self.component_names[type_idx] if type_idx < len(self.component_names) else f"Type {type_idx}"
            details_to_log.append(f"  - Layer {layer_idx} ({component_name}): Avg Importance = {score:.4e}")
        
        log_msg += "\n".join(details_to_log)
        print_log(log_msg, logger='current') # Print the list of winners
        print_log(f"Selected Top-{len(winners)} components based on average importance.", logger='current')
        # Optional: Log the winners for debugging
        # print_log(f"Winners (Layer, Type): {winners}", logger='current', level=logging.DEBUG)

        # --- 4. Set requires_grad ---

        total_peft_params = 0
        trainable_peft_params = 0
        keywords = [k for sublist in self.keys for k in sublist] # Flatten keywords

        for fish_params in self.optimizer.param_groups:
            for param, name in zip(fish_params['params'], fish_params['names']):
                if param.grad is not None and 'backbone' in name and any(k in name for k in keywords):
                    component_info = self._get_component_info(name)
                    total_peft_params += param.numel()
                    if component_info:
                        is_winner = component_info in winners
                        if is_winner:
                            trainable_peft_params += param.numel()

        print_log(f"Activated {len(winners)} PEFT components. "
                    f"Trainable PEFT parameters: {trainable_peft_params / 1e6:.4f}M / {total_peft_params / 1e6:.4f}M", 
                    logger='current')
        self.params_count.append(trainable_peft_params/ 1e6)
        print_log(f"Params History:{self.params_count}", logger='current')
        print_log(f"Min:{min(self.params_count)}  Max:{max(self.params_count)}  Average:{sum(self.params_count)/len(self.params_count)}", logger='current')
        # --- 5. Reset State ---
        self.importance_stats.clear() # Reset scores for the next evaluation phase
        return winners

    def update_params(
        self,
        loss: torch.Tensor,
        step_kwargs: Optional[Dict] = None,
        zero_kwargs: Optional[Dict] = None,
        model = None,
    ) -> None:
        """
        Overridden update_params method to include gradient masking.
        """
        if step_kwargs is None:
            step_kwargs = {}
        if zero_kwargs is None:
            zero_kwargs = {}
            
        loss = self.scale_loss(loss)
        self.backward(loss)
        
        if self.is_evaluate and not self.warm_up:
            self.accumulate_importance()
            self.evaluate_counter+= 1
            
            if self. evaluate_counter >= self.num_samples:
                print_log(f"Iter [{self.current_iter}]: Evaluation phase complete. Selecting top adapters...", logger='current')
                winners = self.evaluate_adapter()
                model.winners = winners
                self.evaluate_counter = 0
                self.is_evaluate = False
                
            self.zero_grad(**zero_kwargs)
                
        else:
            self.current_iter+=1
            if self.should_update():
                self.step(**step_kwargs)
                self.zero_grad(**zero_kwargs)
                
            if self.warm_up:
                if self.current_iter == self.warm_up_step:
                    self.warm_up = False
                    self.is_evaluate = True
                    model.winners = model.all_winners

            if self.current_iter % self.update_interval == 0:
                self.is_evaluate = True
                model.winners = model.all_winners
                