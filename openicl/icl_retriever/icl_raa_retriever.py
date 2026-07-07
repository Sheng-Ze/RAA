"""Response-Aligned Anchor retriever for in-context demonstration selection."""

from typing import Any, Dict, List, Optional, Tuple
import random

import numpy as np
import torch
import tqdm
import transformers
from accelerate import Accelerator
from transformers import AutoModelForCausalLM

from openicl import DatasetReader, PromptTemplate
from openicl.icl_retriever.icl_topk_retriever import TopkRetriever
from openicl.utils.logging import get_logger


logger = get_logger(__name__)


class RAARetriever(TopkRetriever):
    """Retrieve demonstrations with Response-Aligned Anchor (RAA) scoring."""

    def __init__(
        self,
        dataset_reader: DatasetReader,
        ice_separator: Optional[str] = "\n",
        ice_eos_token: Optional[str] = "\n",
        prompt_eos_token: Optional[str] = "",
        sentence_transformers_model_name: Optional[str] = "all-mpnet-base-v2",
        ice_num: Optional[int] = 1,
        candidate_num: Optional[int] = 1,
        index_split: Optional[str] = "train",
        test_split: Optional[str] = "test",
        tokenizer_name: Optional[str] = "gpt2-xl",
        ce_model_name: Optional[str] = "gpt2-xl",
        batch_size: Optional[int] = 1,
        select_time: Optional[int] = 5,
        accelerator: Optional[Accelerator] = None,
        ice_template: Optional[PromptTemplate] = None,
        prompt_template: Optional[PromptTemplate] = None,
        labels: Optional[List[Any]] = None,
        seed: Optional[int] = 1,
        alpha: Optional[float] = 0.6,
        metric_model: Optional[Any] = None,
        prob: Optional[str] = None,
        anchor: Optional[str] = None,
    ) -> None:
        super().__init__(
            dataset_reader,
            ice_separator,
            ice_eos_token,
            prompt_eos_token,
            sentence_transformers_model_name,
            ice_num,
            index_split,
            test_split,
            tokenizer_name,
            batch_size,
            accelerator,
        )

        self.anchor = anchor
        self.ce_model_name = ce_model_name
        self.metric_model = metric_model
        self.candidate_num = int(candidate_num or 1)
        self.select_time = int(select_time or 1)
        self.ice_template = ice_template
        self.prompt_template = prompt_template
        self.labels = labels
        self.seed = seed
        self.prob = prob
        self.index_split = index_split
        self.test_split = test_split

        self.alpha = float(alpha if alpha is not None else 0.2)
        if not np.isfinite(self.alpha):
            self.alpha = 0.2
        self.alpha = float(np.clip(self.alpha, 0.0, 1.0))

        self._ice_cache: Dict[int, Tuple[str, int]] = {}
        self._input_sum_cache: Dict[Tuple[Any, ...], float] = {}
        self._input_target_avg_cache: Dict[
            Tuple[Any, ...], Tuple[float, float]
        ] = {}
        self._dummy_label_cache = None
        self._token_len_cache: Dict[str, int] = {}

    def retrieve(self) -> List[List[int]]:
        return self.topk_search()

    def topk_search(self) -> List[List[int]]:
        transformers.set_seed(self.seed)
        self._ensure_metric_model()

        res_list = self.forward(self.dataloader)
        rtr_idx_list: List[List[int]] = [[] for _ in range(len(res_list))]

        topk_n = min(max(int(self.candidate_num), 1), len(self.index_ds))
        if topk_n <= 0:
            return rtr_idx_list

        logger.info("Retrieving data for test set with RAA...")

        for entry in tqdm.tqdm(res_list, disable=not self.is_main_process):
            query_idx = int(entry["metadata"]["id"])

            embedding = np.expand_dims(entry["embed"], axis=0)
            near_ids = self.index.search(embedding, topk_n)[1][0].tolist()
            near_ids = [int(idx) for idx in near_ids if int(idx) >= 0]

            if not near_ids:
                rtr_idx_list[query_idx] = []
                continue

            if len(near_ids) <= int(self.ice_num):
                rtr_idx_list[query_idx] = near_ids[: int(self.ice_num)][::-1]
                continue

            valid_pos = self._select_validation_example(
                query_idx=query_idx,
                near_ids=near_ids,)

            valid_pos = int(np.clip(valid_pos, 0, len(near_ids) - 1))
            valid_idx = int(near_ids[valid_pos])

            candidate_records = self._score_candidates(
                query_idx=query_idx,
                valid_idx=valid_idx,
                near_ids=near_ids,
            )

            if not candidate_records:
                fallback_ids = [idx for idx in near_ids if idx != valid_idx]
                if not fallback_ids:
                    fallback_ids = [valid_idx]
                rtr_idx_list[query_idx] = fallback_ids[: int(self.ice_num)][::-1]
                continue

            target_values = np.asarray(
                [record["target_delta"] for record in candidate_records],
                dtype=np.float64,
            )
            consistency_values = np.asarray(
                [record["consistency"] for record in candidate_records],
                dtype=np.float64,
            )

            cond_scores = (
                (1.0 - self.alpha) * target_values
                + self.alpha * consistency_values
            )
            sorted_local = np.argsort(cond_scores)

            selected_ids = [
                int(candidate_records[int(local_idx)]["demo_idx"])
                for local_idx in sorted_local[: int(self.ice_num)]
            ]

            if len(selected_ids) < int(self.ice_num):
                for near_idx in near_ids:
                    near_idx = int(near_idx)
                    if near_idx == valid_idx:
                        continue
                    if near_idx not in selected_ids:
                        selected_ids.append(near_idx)
                    if len(selected_ids) >= int(self.ice_num):
                        break

            if not selected_ids:
                selected_ids = [valid_idx]

            # Better demonstrations are placed closer to the query.
            rtr_idx_list[query_idx] = selected_ids[: int(self.ice_num)][::-1]

        return rtr_idx_list

    def _select_validation_example(
        self,
        query_idx: int,
        near_ids: List[int],
    ) -> int:
        """Select a validation anchor by probe-induced response alignment."""
        near_ids = [int(idx) for idx in near_ids]
        if not near_ids:
            return 0

        anchor_budget = max(1, int(self.select_time or 1))
        anchor_budget = min(
            anchor_budget,
            max(len(near_ids) // 2, 1),
        )
        anchor_positions = list(range(anchor_budget))
        probe_positions = [anchor_budget]

        if not anchor_positions or not probe_positions:
            return 0

        probe_ids = [int(near_ids[position]) for position in probe_positions]

        try:
            query_profile = self._cal_response_profile(
                sample_idx=query_idx,
                probe_indices=probe_ids,
                split=self.test_split,
            )

            distance_list = []
            for anchor_pos in anchor_positions:
                anchor_idx = int(near_ids[anchor_pos])
                anchor_profile = self._cal_response_profile(
                    sample_idx=anchor_idx,
                    probe_indices=probe_ids,
                    split=self.index_split,
                )
                distance = self._profile_distance(query_profile, anchor_profile)
                distance_list.append((anchor_pos, distance))

            distance_list.sort(key=lambda item: item[1])
            if not distance_list or not np.isfinite(distance_list[0][1]):
                return 0

            return int(distance_list[0][0])

        except Exception as exc:
            if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.warning(
                "Response-aligned anchor selection failed for query_idx=%s: %s. "
                "Fallback to near_ids[0].",
                query_idx,
                exc,
            )
            return 0

    def _cal_response_profile(
        self,
        sample_idx: int,
        probe_indices: List[int],
        split: str,
    ) -> np.ndarray:
        """Calculate the probe-induced input-NLL response profile."""
        empty_nll = self._cal_input_sum_nll(
            sample_idx=sample_idx,
            ice="",
            mask_length=1,
            split=split,
            ice_key="EMPTY",
        )

        profile = []
        for probe_idx in probe_indices:
            probe_idx = int(probe_idx)
            ice, mask_length = self._get_ice_and_len(probe_idx)
            probe_nll = self._cal_input_sum_nll(
                sample_idx=sample_idx,
                ice=ice,
                mask_length=mask_length,
                split=split,
                ice_key=("DEMO", probe_idx),
            )
            profile.append(float(probe_nll - empty_nll))

        return np.asarray(profile, dtype=np.float64)

    @staticmethod
    def _profile_distance(
        profile_a: np.ndarray,
        profile_b: np.ndarray,
    ) -> float:
        """Calculate mean absolute distance between two response profiles."""
        profile_a = np.asarray(profile_a, dtype=np.float64)
        profile_b = np.asarray(profile_b, dtype=np.float64)

        min_len = min(len(profile_a), len(profile_b))
        if min_len <= 0:
            return float("inf")

        diff = profile_a[:min_len] - profile_b[:min_len]
        finite_mask = np.isfinite(diff)
        if not np.any(finite_mask):
            return float("inf")

        return float(np.mean(np.abs(diff[finite_mask])))

    def _score_candidates(
        self,
        query_idx: int,
        valid_idx: int,
        near_ids: List[int],
    ) -> List[Dict[str, Any]]:
        """Score retrieved candidates one at a time using the original RAA rule."""
        candidate_records: List[Dict[str, Any]] = []

        for demo_idx in near_ids:
            demo_idx = int(demo_idx)

            # The selected anchor is the evaluation proxy, not a candidate demo.
            if demo_idx == int(valid_idx):
                continue

            ice, mask_length = self._get_ice_and_len(demo_idx)
            demo_key = ("DEMO", demo_idx)

            query_nll = self._cal_input_sum_nll(
                sample_idx=query_idx,
                ice=ice,
                mask_length=mask_length,
                split=self.test_split,
                ice_key=demo_key,
            )
            valid_input_avg, valid_target_avg = self._cal_input_target_avg_nll(
                sample_idx=valid_idx,
                ice=ice,
                mask_length=mask_length,
                split=self.index_split,
                ice_key=demo_key,
            )

            candidate_records.append(
                {
                    "demo_idx": demo_idx,
                    "target_delta": float(valid_target_avg + valid_input_avg),
                    "consistency": float(query_nll),
                }
            )

        return candidate_records

    def _cal_input_sum_nll(
        self,
        sample_idx: int,
        ice: str,
        mask_length: int,
        split: str,
        ice_key: Optional[Any] = None,
    ) -> float:
        """Calculate summed input NLL without scoring the target label."""
        if ice_key is None:
            ice_key = ("RAW", len(ice), hash(ice))

        cache_key = (
            "input_sum",
            str(split),
            int(sample_idx),
            ice_key,
            int(mask_length),
        )
        if cache_key in self._input_sum_cache:
            return self._input_sum_cache[cache_key]

        _, prefix_text = self._build_prompt_and_prefix(
            sample_idx=sample_idx,
            ice=ice,
            split=split,
            use_dummy_target=True,
        )
        end_length = self._token_len(prefix_text)

        sum_nll, count = self.cal_span_nll(
            input_text=prefix_text,
            start_length=mask_length,
            end_length=end_length,
        )
        input_nll = 0.0 if count <= 0 else float(sum_nll)

        self._input_sum_cache[cache_key] = input_nll
        return input_nll

    def _cal_input_target_avg_nll(
        self,
        sample_idx: int,
        ice: str,
        mask_length: int,
        split: str,
        ice_key: Optional[Any] = None,
    ) -> Tuple[float, float]:
        """Calculate input and target average NLLs with one forward pass."""
        if ice_key is None:
            ice_key = ("RAW", len(ice), hash(ice))

        cache_key = (
            "input_target_avg",
            str(split),
            int(sample_idx),
            ice_key,
            int(mask_length),
        )
        if cache_key in self._input_target_avg_cache:
            return self._input_target_avg_cache[cache_key]

        prompt, prefix_text = self._build_prompt_and_prefix(
            sample_idx=sample_idx,
            ice=ice,
            split=split,
            use_dummy_target=False,
        )
        input_end_length = self._token_len(prefix_text)
        full_length = self._token_len(prompt)

        (input_sum, input_count), (target_sum, target_count) = self.cal_multi_span_nll(
            input_text=prompt,
            spans=[
                (mask_length, input_end_length),
                (input_end_length, full_length),
            ],
        )

        input_avg = (
            0.0
            if input_count <= 0
            else float(input_sum) / float(input_count)
        )
        target_avg = (
            float("inf")
            if target_count <= 0
            else float(target_sum) / float(target_count)
        )

        result = (input_avg, target_avg)
        self._input_target_avg_cache[cache_key] = result
        return result

    def _build_prompt_and_prefix(
        self,
        sample_idx: int,
        ice: str,
        split: str,
        use_dummy_target: bool,
    ) -> Tuple[str, str]:
        """Build the full prompt and the prefix ending before the answer span."""
        dataset = self._get_dataset_by_split(split)
        entry = dataset[int(sample_idx)]

        true_label = entry[self.dataset_reader.output_column]
        true_label = self._normalize_label_key(true_label)

        if use_dummy_target:
            label_for_prompt = self._get_dummy_label(default=true_label)
        else:
            label_for_prompt = true_label
        label_for_prompt = self._normalize_label_key(label_for_prompt)

        prompt = self.generate_label_prompt(
            int(sample_idx),
            ice,
            label_for_prompt,
            self.ice_template,
            self.prompt_template,
            split=split,
        )
        prefix_text = self._prefix_before_answer(prompt)
        return prompt, prefix_text

    def _get_dataset_by_split(self, split: str):
        """Return the dataset associated with a split name."""
        split = str(split)

        if split == str(self.index_split):
            return self.index_ds
        if split == str(self.test_split):
            return self.test_ds
        if split in ["train", "index", "valid", "validation"]:
            return self.index_ds
        if split in ["test", "dev"]:
            return self.test_ds
        if hasattr(self.dataset_reader, "dataset") and split in self.dataset_reader.dataset:
            return self.dataset_reader.dataset[split]

        return self.index_ds

    def _get_template_dict(self) -> Optional[Dict[Any, Any]]:
        """Return the template dictionary for dict-based OpenICL templates."""
        if self.prompt_template is not None:
            template_obj = self.prompt_template
        elif self.ice_template is not None:
            template_obj = self.ice_template
        else:
            return None

        template = getattr(template_obj, "template", None)
        return template if isinstance(template, Dict) else None

    def _normalize_label_key(self, label: Any) -> Any:
        """Normalize a label to match the key type used by a dict template."""
        template = self._get_template_dict()
        if template is None or label in template:
            return label

        if isinstance(label, str):
            try:
                int_label = int(label)
                if int_label in template:
                    return int_label
            except Exception:
                pass

        try:
            str_label = str(label)
            if str_label in template:
                return str_label
        except Exception:
            pass

        return label

    def _get_dummy_label(self, default: Any) -> Any:
        """Return a legal label key used only to construct the query answer slot."""
        if self._dummy_label_cache is not None:
            return self._dummy_label_cache

        template = self._get_template_dict()
        if template:
            self._dummy_label_cache = next(iter(template))
            return self._dummy_label_cache

        if self.labels:
            self._dummy_label_cache = self._normalize_label_key(self.labels[0])
            return self._dummy_label_cache

        try:
            labels = self.get_labels(self.ice_template, self.prompt_template)
            if labels:
                self._dummy_label_cache = self._normalize_label_key(labels[0])
                return self._dummy_label_cache
        except Exception:
            pass

        self._dummy_label_cache = self._normalize_label_key(default)
        return self._dummy_label_cache

    def _prefix_before_answer(self, prompt: str) -> str:
        """Extract the prompt prefix before the answer span."""
        key_word = self._get_key_word()
        if key_word is not None:
            try:
                return prompt[: prompt.rindex(key_word) + len(key_word)]
            except ValueError:
                pass

        return prompt

    def _get_key_word(self) -> Optional[str]:
        """Extract the first keyword after ``</text>`` from the template."""
        try:
            if self.prompt_template is not None:
                template = self.prompt_template.template
            elif self.ice_template is not None:
                template = self.ice_template.template
            else:
                return None

            if isinstance(template, Dict):
                first_key = next(iter(template))
                tail = template[first_key].split("</text>")[-1].split()
            else:
                tail = template.split("</text>")[-1].split()

            return tail[0] if tail else None

        except Exception:
            return None

    def _get_ice_and_len(self, demo_idx: int) -> Tuple[str, int]:
        """Generate one demonstration and cache its tokenized length."""
        demo_idx = int(demo_idx)

        cached = self._ice_cache.get(demo_idx)
        if cached is not None:
            return cached

        ice = self.generate_ice([demo_idx], ice_template=self.ice_template)
        mask_length = self._token_len(ice)
        self._ice_cache[demo_idx] = (ice, mask_length)
        return ice, mask_length

    def _token_len(self, text: str) -> int:
        """Return tokenized text length with a local cache."""
        cached = self._token_len_cache.get(text)
        if cached is not None:
            return int(cached)

        length = len(self.tokenizer(text, verbose=False)["input_ids"])
        self._token_len_cache[text] = int(length)
        return int(length)

    def _ensure_metric_model(self) -> None:
        """Load or reuse the causal language model used for NLL scoring."""
        if self.metric_model is not None:
            self.metric_model.eval()
            return

        logger.info("Load model %s for RAA scoring...", self.ce_model_name)

        model_kwargs: Dict[str, Any] = {}
        if str(self.device).startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.float16
            model_kwargs["low_cpu_mem_usage"] = True

        self.metric_model = AutoModelForCausalLM.from_pretrained(
            self.ce_model_name,
            **model_kwargs,
        )

        try:
            self.metric_model.config.use_cache = False
        except Exception:
            pass

        self.metric_model.to(self.device)
        self.metric_model.eval()

    def cal_span_nll(
        self,
        input_text: str,
        start_length: int,
        end_length: int,
    ) -> Tuple[float, float]:
        """Calculate total NLL and token count for one token span."""
        return self.cal_multi_span_nll(
            input_text=input_text,
            spans=[(start_length, end_length)],
        )[0]

    def cal_multi_span_nll(
        self,
        input_text: str,
        spans: List[Tuple[int, int]],
    ) -> List[Tuple[float, float]]:
        """Calculate NLLs for multiple spans of one prompt in one forward pass."""
        self._ensure_metric_model()

        old_padding_side = getattr(self.tokenizer, "padding_side", "right")
        try:
            self.tokenizer.padding_side = "right"
        except Exception:
            old_padding_side = None

        try:
            inputs = self.tokenizer(
                [input_text],
                return_tensors="pt",
                padding=True,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            with torch.inference_mode():
                outputs = self.metric_model(**inputs)

            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = inputs["input_ids"][..., 1:].contiguous()

            attention_mask = inputs.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(
                    inputs["input_ids"],
                    device=self.device,
                )
            shift_attention_mask = attention_mask[..., 1:].contiguous()

            labels_for_loss = shift_labels.clone()
            labels_for_loss = labels_for_loss.masked_fill(
                shift_attention_mask == 0,
                -100,
            )

            loss_fct = torch.nn.CrossEntropyLoss(
                reduction="none",
                ignore_index=-100,
            )
            vocab_size = shift_logits.size(-1)
            token_loss = loss_fct(
                shift_logits.reshape(-1, vocab_size),
                labels_for_loss.reshape(-1),
            ).view(shift_labels.size())

            seq_len = max(int(attention_mask[0].sum().item()) - 1, 0)
            results: List[Tuple[float, float]] = []

            for start_length, end_length in spans:
                # A token-length boundary L maps to shifted loss index L - 1.
                start = max(int(start_length) - 1, 0)
                end = min(int(end_length) - 1, seq_len)

                if end <= start or start >= seq_len:
                    results.append((0.0, 0.0))
                    continue

                span_loss = token_loss[0, start:end]
                score = float(span_loss.sum().detach().cpu().item())
                count = float(end - start)
                results.append((score, count))

            return results

        finally:
            if old_padding_side is not None:
                try:
                    self.tokenizer.padding_side = old_padding_side
                except Exception:
                    pass
