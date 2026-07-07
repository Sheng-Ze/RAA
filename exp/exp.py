import os
import torch
import argparse

from transformers import set_seed
from datasets import load_dataset
from accelerate import Accelerator
from openicl import *

subj_tp_dict = {
    0: "</E>Input: </text> Type: objective",
    1: "</E>Input: </text> Type: subjective"
}
subj_template = PromptTemplate(subj_tp_dict, {'text': '</text>'}, ice_token='</E>')

sst2_tp_dict = {
    0: "</E>Review: </text> Sentiment: positive",
    1: "</E>Review: </text> Sentiment: negative"
}
sst2_template = PromptTemplate(sst2_tp_dict, {'text': '</text>'}, ice_token='</E>')

sst5_tp_dict = {
    0: "</E>Review: </text> Sentiment: terrible",
    1: "</E>Review: </text> Sentiment: bad",
    2: "</E>Review: </text> Sentiment: okay",
    3: "</E>Review: </text> Sentiment: good",
    4: "</E>Review: </text> Sentiment: great",
}
sst5_template = PromptTemplate(sst5_tp_dict, {'text': '</text>'}, ice_token='</E>')

cr_tp_dict = {
    0: "</E>Review: </text> Sentiment: negative",
    1: "</E>Review: </text> Sentiment: positive"
}
cr_template = PromptTemplate(cr_tp_dict, {'text': '</text>'}, ice_token='</E>')

ag_news_tp_dict = {
    0: "</E>Input: </text> Type: world",
    1: "</E>Input: </text> Type: sports",
    2: "</E>Input: </text> Type: business",
    3: "</E>Input: </text> Type: technology",
}
ag_news_template = PromptTemplate(ag_news_tp_dict, {'text': '</text>'}, ice_token='</E>')

trec_tp_dict = {
    0: "</E>\"</text>\" It is about abbreviation.",
    1: "</E>\"</text>\" It is about entity.",
    2: "</E>\"</text>\" It is about description and abstract concept.",
    3: "</E>\"</text>\" It is about human being.",
    4: "</E>\"</text>\" It is about location.",
    5: "</E>\"</text>\" It is about numeric value."
}
trec_template = PromptTemplate(trec_tp_dict, column_token_map={'text' : '</text>'}, ice_token='</E>')

xnli_tp_dict = {
    0: "</E></text1> Can we know </text>? Yes.",
    1: "</E></text1> Can we know </text>? Maybe.",
    2: "</E></text1> Can we know </text>? No."
}
xnli_template = PromptTemplate(xnli_tp_dict, {'premise': '</text1>', 'hypothesis': '</text>'}, ice_token='</E>')

qnli_tp_dict = {
    0: "</E></text1> Can we know </text>? Yes.",
    1: "</E></text1> Can we know </text>? No."
}
qnli_template = PromptTemplate(qnli_tp_dict, {'sentence': '</text1>', 'question': '</text>'}, ice_token='</E>')

cmsqa_template=PromptTemplate(
    {
        'A': "</E>Answer the following question:\n</text>\nAnswer: </Ans1>",
        'B': "</E>Answer the following question:\n</text>\nAnswer: </Ans2>",
        'C': "</E>Answer the following question:\n</text>\nAnswer: </Ans3>",
        'D': "</E>Answer the following question:\n</text>\nAnswer: </Ans4>",
        'E': "</E>Answer the following question:\n</text>\nAnswer: </Ans5>",
    },
    {'question':'</text>', 'A': '</Ans1>', 'B': '</Ans2>', 'C': '</Ans3>', 'D': '</Ans4>', 'E': '</Ans5>'},
    ice_token='</E>' 
)

templates = {
    'sst2': sst2_template,
    'snli': xnli_template,
    'subj': subj_template,
    "sst5": sst5_template,
    'cr': cr_template,
    "ag_news": ag_news_template,
    "mnli": xnli_template,
    "qnli": qnli_template,
    "trec": trec_template,
    "commonsense_qa": cmsqa_template
}

data_paths = {
    "cr": ["SetFit/CR", None],
    "trec": ["trec", None],
    "commonsense_qa": ["commonsense_qa", None],
    'subj': ['SetFit/subj', None],
    'sst2': ["gpt3mix/sst2", None],
    "sst5": ["SetFit/sst5", None],
    "qnli": ["glue", "qnli"],
    "ag_news": ["ag_news", None],
    'snli': ['snli', None],
    'mnli': ['LysandreJik/glue-mnli-train', None]
}

input_columns={
    'sst2': ["text"],
    'subj': ['text'],
    "sst5": ["text"],
    "cr": ["text"],
    "ag_news": ["text"],
    'snli': ['premise', 'hypothesis'],
    'mnli': ['premise', 'hypothesis'],
    "qnli": ["sentence", "question"],
    "trec": ["text"],
    "commonsense_qa": ['question', 'A', 'B', 'C', 'D', 'E']
}

output_columns={
    'sst2': 'label',
    'subj': 'label',
    "sst5": 'label',
    'cr': 'label',
    "ag_news": 'label',
    'snli': 'label',
    'mnli': 'label',
    "qnli": 'label',
    "trec": 'coarse_label',
    "commonsense_qa": "answerKey"
}

test_split={
    'sst2': 'test',
    "subj": 'test',
    "sst5": 'test',
    "cr": 'test',
    "ag_news": 'test',
    'snli': 'test',
    "trec": 'test',
    'mnli': 'validation', # cannot get gold labels for the test split
    "qnli": 'validation',
    "commonsense_qa": "validation"
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="random", type=str)
    parser.add_argument("--model_name", default="/data/xxx/models/gpt2-xl", type=str)
    parser.add_argument("--ce_model_name", default=None)
    parser.add_argument("--sentence_transformers_model_name", default="sentence-transformers/all-mpnet-base-v2", type=str)
    parser.add_argument("--tasks", nargs="+", default=data_paths.keys(), type=str)
    parser.add_argument("--output_path", default="./results", type=str)
    parser.add_argument("--ice_num", default=8, type=int)
    parser.add_argument("--candidate_num", default=30, type=int)
    parser.add_argument("--select_time", default=10, type=int)
    parser.add_argument("--ret_bsz", default=1, type=int)
    parser.add_argument("--inf_bsz", default=1, type=int)
    parser.add_argument("--seed", default=1, type=int)
    parser.add_argument("--alpha", default=0.5, type=float)
    parser.add_argument("--normalized", default=True, type=bool)
    parser.add_argument("--debug", default=False, action="store_true")
    
    args = parser.parse_args()
    return args

def get_retriever(args, data, task_name, accelerator):
    if args.method == 'prompting':
        return ZeroRetriever(
            data,
            test_split=test_split[task_name],
            accelerator=accelerator
        )
    elif args.method == 'random':
        return RandomRetriever(
            data,
            ice_num=args.ice_num,
            seed=args.seed,
            test_split=test_split[task_name],
            accelerator=accelerator
        )
    elif args.method == 'bm25':
        return BM25Retriever(
            data,
            ice_num=args.ice_num,
            test_split=test_split[task_name],
            accelerator=accelerator
        )
    elif args.method == 'topk':
        return TopkRetriever(
            data,
            ice_num=args.ice_num,
            batch_size=args.ret_bsz,
            test_split=test_split[task_name],
            tokenizer_name=args.model_name,
            sentence_transformers_model_name=args.sentence_transformers_model_name,
            accelerator=accelerator
        )
    elif args.method == 'dpp':
        return DPPRetriever(
            data,
            ice_num=args.ice_num,
            candidate_num=args.candidate_num,
            seed=args.seed,
            batch_size=args.ret_bsz,
            test_split=test_split[task_name],
            sentence_transformers_model_name=args.sentence_transformers_model_name,
            tokenizer_name=args.model_name,
            accelerator=accelerator
        )
    elif args.method == 'mdl':
        return MDLRetriever(
            data,
            ice_num=args.ice_num,
            candidate_num=args.candidate_num,
            select_time=args.select_time,
            seed=args.seed,
            batch_size=args.ret_bsz,
            test_split=test_split[task_name],
            sentence_transformers_model_name=args.sentence_transformers_model_name,
            tokenizer_name=args.model_name,
            ce_model_name=args.ce_model_name,
            ice_template=templates[task_name],
            prompt_template=templates[task_name],
            accelerator=accelerator
        )
    elif args.method == 'raa':
        return RAARetriever(
            data,
            ice_num=args.ice_num,
            candidate_num=args.candidate_num,
            select_time=args.select_time,
            seed=args.seed,
            batch_size=args.ret_bsz,
            test_split=test_split[task_name],
            sentence_transformers_model_name=args.sentence_transformers_model_name,
            tokenizer_name=args.model_name,
            ce_model_name=args.ce_model_name,
            ice_template=templates[task_name],
            prompt_template=templates[task_name],
            accelerator=accelerator,
            alpha=args.alpha
        )
    elif args.method == 'cone':
        return ConERetriever(
            data,
            ice_num=args.ice_num,
            candidate_num=args.candidate_num,
            sentence_transformers_model_name=args.sentence_transformers_model_name,
            tokenizer_name=args.model_name,
            model_tokenizer_name=args.model_name,
            ce_model_name=args.ce_model_name,
            select_time=args.candidate_num,
            seed=args.seed,
            batch_size=args.ret_bsz,
            test_split=test_split[task_name],
            ice_template=templates[task_name],
            prompt_template=templates[task_name],
            accelerator=accelerator,
            fp16=args.fp16,
            backend=args.backend
        )
    else:
        raise NotImplementedError
    
def get_output_filename(args, task_name):
    if args.method == 'prompting':
        return f"{args.method}_{task_name}_result.txt"
    elif args.method in ['bm25', 'topk']:
        return f"{args.method}_{task_name}_{args.ice_num}_shot_result.txt"
    elif args.method == 'random':
        return f"{args.method}_{task_name}_seed_{args.seed}_{args.ice_num}_shot_result.txt"
    elif args.method in ['dpp', 'cone']:
        return f"{args.method}_{task_name}_candidate_num_{args.candidate_num}_{args.ice_num}_shot_result.txt"
    elif args.method == 'mdl':
        return f"{args.method}_{task_name}_seed_{args.seed}_candidate_num_{args.candidate_num}_select_time_{args.select_time}_{args.ice_num}_shot_result.txt"
    elif args.method == 'dva':
        return f"{args.method}_{task_name}_candidate_num_{args.candidate_num}_alpha_{args.alpha}_{args.ice_num}_shot_result.txt"
    else:
        raise NotImplementedError

        
# Preprocess for commonsense_qa
def pre_process(example):
    for i in range(5):
        example[chr(ord('A') + i)] = example['choices']['text'][i]
    return example

def main():
    args = parse_args()
    if args.ce_model_name is None:
        args.ce_model_name = args.model_name
    
    for task_name in args.tasks:
        set_seed(args.seed)
        
        # Prepare output file path
        model_name = os.path.basename(args.model_name)
        output_json_filepath = os.path.join(args.output_path, model_name, task_name)
        os.makedirs(output_json_filepath, exist_ok=True)
        filename = get_output_filename(args, task_name)
        if args.reversed and args.method not in ['random', 'prompting', 'mdl']:
            filename = filename.replace(args.method, f"{args.method}_reversed")
        if args.rand_order and args.method not in ['random', 'prompting', 'mdl']:
            filename = filename.replace(args.method, f"{args.method}_rand_order")
        if os.path.exists(os.path.join(output_json_filepath, filename)) and not args.restart:
            with open(os.path.join(output_json_filepath, filename), "r") as f:
                results = f.readlines()
                for r in results:
                    print(r)
            continue
        
        # Prepare data
        accelerator = Accelerator()
        path, name = data_paths[task_name]
        dataset = load_dataset(path=path,name=name)
        if task_name == 'commonsense_qa':
            dataset = dataset.map(pre_process).remove_columns(['question_concept', 'id', 'choices'])
        elif task_name == 'snli':
            dataset = dataset.filter(lambda example: example["label"] != -1)
            
        if args.debug:
            dataset = dataset[test_split[task_name]].select(range(5))
            
        data = DatasetReader(dataset, input_columns=input_columns[task_name], output_column=output_columns[task_name], test_split=test_split[task_name])
        
        # Prepare retriever
        retriever = get_retriever(args, data, task_name, accelerator)
        
        # Prepare inferencer
        inferencer = PPLInferencer(
            model_name=args.model_name,
            tokenizer=args.model_name,
            output_json_filepath=output_json_filepath,
            batch_size=args.inf_bsz,
            accelerator=accelerator,
        )
        
        # Start inferencing
        predictions = inferencer.inference(retriever, ice_template=templates[task_name], prompt_template=templates[task_name], output_json_filename=f'{args.method}_seed_{args.seed}_{args.ice_num}_shot')
        scores = AccEvaluator().score(predictions=predictions, references=data.references)
        print(f"{task_name}: {scores}")
        with open(os.path.join(output_json_filepath, filename), "w") as f:
            f.write(f"{task_name}: {scores}")
        torch.cuda.empty_cache()

if __name__ == '__main__':
    main()