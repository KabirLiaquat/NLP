"""M508C Warehouse fulfilment request classification — standalone local experiment.

Adapted from the final notebook. Model training and evaluation remain unchanged.
Run python run_experiment.py --help for configuration.
"""
import argparse
import csv
import importlib.util
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_FILENAME = "bitext-retail-ecommerce-llm-chatbot-training-dataset.csv"

def read_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(os.environ.get("WAREHOUSE_DATA_CSV", str(PROJECT_ROOT / "data" / DATASET_FILENAME))),
                        help="Path to the original Bitext CSV.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "warehouse_review_results" / "local_run",
                        help="Destination for generated results and trained models.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Training device; inference always uses CPU.")
    parser.add_argument("--check-data", action="store_true",
                        help="Validate the input CSV without importing ML libraries or training.")
    return parser.parse_args()

def check_dataset(csv_path):
    if not csv_path.is_file():
        raise SystemExit(f"Dataset not found: {csv_path}\nPlace the original CSV in data/{DATASET_FILENAME}, or pass --data.")
    with csv_path.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        missing = {"instruction", "intent", "category", "tags", "response"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit("Missing required columns: " + ", ".join(sorted(missing)))
        count = sum(1 for _ in reader)
    if count == 0:
        raise SystemExit("CSV contains no requests.")
    print(f"Dataset check passed: {count:,} rows; all five required columns present.")
    if count != 44884:
        print("Note: the recorded Colab experiment used 44,884 source rows.")

def check_environment():
    packages = ["numpy", "pandas", "matplotlib", "seaborn", "sklearn", "scipy", "nltk",
                "torch", "threadpoolctl", "wordcloud", "joblib", "pyspark"]
    missing = [package for package in packages if importlib.util.find_spec(package) is None]
    if missing:
        raise SystemExit("Missing Python packages: " + ", ".join(missing) + "\nRun python -m pip install -r requirements.txt")
    java_home = os.environ.get("JAVA_HOME")
    java_name = "java.exe" if os.name == "nt" else "java"
    java_in_home = java_home and (Path(java_home) / "bin" / java_name).is_file()
    if not shutil.which("java") and not java_in_home:
        raise SystemExit("Java is required for Spark. Install JDK 17 and configure JAVA_HOME/PATH.")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

if __name__ == "__main__":
    arguments = read_arguments()
    input_csv = arguments.data.expanduser().resolve()
    check_dataset(input_csv)
    if arguments.check_data:
        raise SystemExit(0)
    check_environment()
    import matplotlib
    matplotlib.use("Agg")

    # --- Notebook code cell 1 ---
    import os, re, random, json, textwrap, platform, copy
    from pathlib import Path
    from collections import Counter
    from time import perf_counter
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    def display(value):
        print(value.to_string(index=False) if isinstance(value, pd.DataFrame) else value)

    def Markdown(message):
        return message
    from nltk.stem import PorterStemmer
    from nltk.corpus import stopwords
    import nltk
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, precision_score, recall_score
    from scipy.stats import binomtest
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from threadpoolctl import threadpool_limits
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from torch.nn.utils.rnn import pack_padded_sequence

    random_seed = 100
    neural_seeds = [100, 101, 102, 103, 104]
    bootstrap_resamples = 3000
    cpu_threads = min(4, os.cpu_count() or 1)
    inference_batch = 64
    if arguments.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.')
    training_device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if arguments.device == 'auto' else arguments.device)
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    def set_seed(seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    set_seed(random_seed)
    output_folder = arguments.output.expanduser().resolve()
    output_folder.mkdir(parents=True, exist_ok=True)
    figure_folder = output_folder / 'figures'
    figure_folder.mkdir(exist_ok=True)
    discussion_file = output_folder / 'discussion.md'
    discussion_file.write_text('# Local experimental discussion\n\n', encoding='utf-8')
    figure_number = 0

    def save_displayed_figures(*args, **kwargs):
        global figure_number
        for figure_id in plt.get_fignums():
            figure = plt.figure(figure_id)
            figure_number += 1
            figure.savefig(figure_folder / f'figure_{figure_number:03d}.png', dpi=180, bbox_inches='tight')
            plt.close(figure)

    plt.show = save_displayed_figures
    sns.set_theme(style='whitegrid')

    def discuss(message):
        display(Markdown(message))
        with discussion_file.open('a', encoding='utf-8') as discussion_log:
            discussion_log.write(message + '\n\n')

    print('Training device:', training_device, '| PyTorch:', torch.__version__)
    print('CPU threads:', cpu_threads, '| Platform:', platform.platform())
    if training_device.type == 'cuda': print('Training GPU:', torch.cuda.get_device_name(0))

    # --- Notebook code cell 3 ---
    def picture_table(table, title, rows=None):
        if isinstance(table, pd.Series):
            table = table.reset_index()
        else:
            table = table.copy()
        if rows is not None:
            table = table.head(rows)
        if not isinstance(table.index, pd.RangeIndex):
            table = table.reset_index()
        if table.empty:
            print(title, ': no records')
            return
        # Size columns from their actual content; wrap long text and headers.
        widths = [min(64, max(14, len(str(col)) + 4,
                              max(len(str(value)) + 4 for value in table[col])))
                  for col in table]
        headers = [textwrap.fill(str(col), width - 4, break_long_words=False)
                   for col, width in zip(table.columns, widths)]
        wrapped = [[textwrap.fill(str(value), width - 4, break_long_words=True)
                    for value, width in zip(row, widths)]
                   for row in table.to_numpy()]
        row_lines = [max(value.count('\n') + 1 for value in row) for row in wrapped]
        header_lines = max(value.count('\n') + 1 for value in headers)
        height_units = [header_lines + 0.7] + [line + 0.5 for line in row_lines]
        figure_width = max(17, sum(widths) * 0.145)
        figure_height = max(2.8, 0.8 + 0.29 * sum(height_units))
        fig, axis = plt.subplots(figsize=(figure_width, figure_height), dpi=140)
        fig.subplots_adjust(left=.01, right=.99, top=1-.55/figure_height,
                            bottom=.12/figure_height)
        axis.axis('off')
        axis.set_title(title, fontsize=15, weight='bold', pad=12)
        grid = axis.table(cellText=wrapped, colLabels=headers, cellLoc='left',
                          bbox=[0, 0, 1, 1], colWidths=np.array(widths)/sum(widths))
        grid.auto_set_font_size(False)
        grid.set_fontsize(11)
        for (row, column), box in grid.get_celld().items():
            box.set_height(height_units[row] / sum(height_units))
            box.PAD = 0.035
            box.set_edgecolor('#787f87')
            box.set_linewidth(.65)
            box.set_facecolor('#e1eaf2' if row == 0 else
                              ('#f4f6f8' if row % 2 == 0 else 'white'))
            if row == 0:
                box.set_text_props(weight='bold', ha='center')
        fig.savefig(output_folder/(re.sub(r'[^a-zA-Z0-9]+','_',title)+'.png'),
                    dpi=200, bbox_inches='tight', pad_inches=.12)
        plt.show()
        plt.close(fig)

    local_csv = input_csv
    retail_requests = pd.read_csv(local_csv)
    assert {'instruction','intent','category','tags','response'} <= set(retail_requests.columns)
    print('Dataset shape:',retail_requests.shape)
    picture_table(retail_requests.head(), 'Original dataset preview')
    picture_table(retail_requests.category.value_counts(), 'Category distribution')
    picture_table(retail_requests.intent.value_counts(), 'Intent distribution')
    picture_table(retail_requests.isna().sum().rename('Missing'), 'Missing values')
    discuss(f"The CSV contains **{len(retail_requests):,} requests**, {retail_requests.shape[1]} attributes, {retail_requests.intent.nunique()} intents and {retail_requests.category.nunique()} broad categories. Missing cells: {retail_requests.isna().sum().sum():,}; exact duplicate rows: {retail_requests.duplicated().sum():,}; duplicate instructions: {retail_requests.instruction.duplicated().sum():,}. The dataset's construction, rather than missing data alone, is the main validity concern.")

    # --- Notebook code cell 5 ---
    warehouse_intents = ['availability_online','cancel_order','change_order','damaged_delivery','delivery_issue','delivery_time','exchange_product','missing_item','return_product_online','track_delivery','track_order','wrong_item']
    warehouse_requests = retail_requests.loc[retail_requests.intent.isin(warehouse_intents),['instruction','intent']].dropna().copy()
    warehouse_requests.columns = ['customer_request','warehouse_intent']
    warehouse_requests = warehouse_requests.drop_duplicates().reset_index(drop=True)
    assert set(warehouse_requests.warehouse_intent)==set(warehouse_intents)
    warehouse_requests['word_count'] = warehouse_requests.customer_request.str.split().str.len()
    warehouse_requests['char_count'] = warehouse_requests.customer_request.str.len()
    picture_table(warehouse_requests.head(10),'Warehouse request preview')
    picture_table(warehouse_requests[['word_count','char_count']].describe().round(2),'Text length statistics')
    for values,title in [(warehouse_requests.warehouse_intent.value_counts(),'Warehouse class distribution'),(warehouse_requests.groupby('warehouse_intent').word_count.mean().sort_values(),'Average words by intent')]:
        axis=values.plot.barh(figsize=(9,5)); axis.bar_label(axis.containers[0],fmt='%.2f' if 'Average' in title else '%d'); axis.set_title(title); plt.tight_layout(); plt.show()
    warehouse_requests[['word_count','char_count']].hist(bins=30,figsize=(10,3)); plt.tight_layout(); plt.show()
    intent_counts = warehouse_requests.warehouse_intent.value_counts()
    length_by_intent = warehouse_requests.groupby('warehouse_intent').word_count.mean()
    discuss(f"Filtering retains **{len(warehouse_requests):,}** requests. Class counts range from {intent_counts.min()} to {intent_counts.max()}. Average words range from {length_by_intent.min():.2f} ({length_by_intent.idxmin()}) to {length_by_intent.max():.2f} ({length_by_intent.idxmax()}). Short requests motivate local n-grams and compact neural networks rather than very large architectures.")

    # --- Notebook code cell 7 ---
    warehouse_stopwords = set(ENGLISH_STOP_WORDS)
    stopword_source = 'scikit-learn English stopwords (fixed, offline)'
    warehouse_stopwords -= {'no','not','nor','never','cannot'}
    warehouse_stemmer = PorterStemmer()

    def prepare_request(customer_request):
        lower = str(customer_request).lower().replace('’', "'")
        expanded = re.sub(r"\bcan't\b", 'can not', lower)
        expanded = re.sub(r"\bwon't\b", 'will not', expanded)
        expanded = re.sub(r"n't\b", ' not', expanded)
        for suffix, full in [("'re",' are'),("'ve",' have'),("'ll",' will'),("'m",' am'),("'d",' would'),("'s",' is')]:
            expanded = re.sub(re.escape(suffix)+r'\b',full,expanded)
        cleaned = re.sub(r'https?://\S+|www\.\S+|<[^>]+>', ' ', expanded)
        cleaned = ' '.join(re.sub(r'[^a-z0-9\s]', ' ', cleaned).split())
        tokens = cleaned.split()
        filtered = [word for word in tokens if word not in warehouse_stopwords]
        normalised = ' '.join(warehouse_stemmer.stem(word) for word in filtered)
        return lower, expanded, cleaned, tokens, filtered, normalised

    def normalize_request(customer_request): return prepare_request(customer_request)[-1]

    print('Stop words:', stopword_source)
    stage_columns = ['lowercase','expanded','cleaned','tokens','filtered_tokens','normalized_request_text']
    warehouse_requests[stage_columns] = pd.DataFrame(warehouse_requests.customer_request.map(prepare_request).tolist(),index=warehouse_requests.index)
    picture_table(warehouse_requests[['customer_request','normalized_request_text','warehouse_intent']].sample(8,random_state=random_seed),'Text before and after cleaning')
    quality_records=[]
    for stage in ['customer_request','lowercase','expanded','cleaned','normalized_request_text']:
        groups = warehouse_requests.groupby(stage).warehouse_intent.nunique()
        quality_records.append([stage,warehouse_requests[stage].duplicated().sum(),int((groups>1).sum())])
    quality_table = pd.DataFrame(quality_records,columns=['Stage','Additional duplicates','Conflicting groups'])
    picture_table(quality_table,'Preprocessing impact')
    conflicting_groups=warehouse_requests.groupby('normalized_request_text').warehouse_intent.nunique()
    conflicting_requests=warehouse_requests[warehouse_requests.normalized_request_text.isin(conflicting_groups[conflicting_groups>1].index)]
    picture_table(conflicting_requests[['customer_request','normalized_request_text','warehouse_intent']].sort_values('normalized_request_text'),'Conflicting examples',rows=12)
    conflicting_requests.to_csv(output_folder/'preprocessing_conflicts.csv',index=False)
    discuss(f"After cleaning, {quality_table.iloc[-1]['Additional duplicates']:,} additional duplicate representations and {quality_table.iloc[-1]['Conflicting groups']} conflicting groups remain; {len(conflicting_requests)} rows are affected. These are retained but grouped during splitting. Stop words and stemming may erase distinctions, so the raw text is kept for contextual models.")

    # --- Notebook code cell 9 ---
    warehouse_words=Counter(word for request in warehouse_requests.filtered_tokens for word in request)
    picture_table(pd.DataFrame(warehouse_words.most_common(20),columns=['Word','Frequency']),'Common words')
    try:
        from wordcloud import WordCloud
        plt.figure(figsize=(10,4)); plt.imshow(WordCloud(width=1200,height=450,background_color='white',random_state=random_seed).generate_from_frequencies(warehouse_words)); plt.axis('off'); plt.show()
    except ImportError:
        print('Optional wordcloud package unavailable; word-frequency table is retained.')
    for size in (2,3):
        phrases=Counter(' '.join(tokens[i:i+size]) for tokens in warehouse_requests.tokens for i in range(len(tokens)-size+1))
        picture_table(pd.DataFrame(phrases.most_common(12),columns=['Phrase','Frequency']),f'Top {size}-grams')
    intent_vocabulary=[]
    for intent, requests in warehouse_requests.groupby('warehouse_intent'):
        counts=Counter(word for request in requests.filtered_tokens for word in request)
        intent_vocabulary.append([intent,', '.join(w for w,n in counts.most_common(10))])
    picture_table(pd.DataFrame(intent_vocabulary,columns=['Intent','Frequent words']),'Intent vocabulary')
    print('Most frequent tokens:',warehouse_words.most_common(5))

    # --- Notebook code cell 11 ---
    profanity_token = 'fucking'
    profanity_counts = warehouse_requests.filtered_tokens.map(
        lambda words: words.count(profanity_token)
    )

    profanity_review = warehouse_requests.assign(
        profanity_occurrences=profanity_counts,
        contains_profanity=profanity_counts.gt(0)
    )

    profanity_by_intent = profanity_review.groupby('warehouse_intent').agg(
        Requests=('customer_request', 'size'),
        Occurrences=('profanity_occurrences', 'sum'),
        Requests_with_token=('contains_profanity', 'sum')
    ).reset_index()

    profanity_by_intent['Requests with token (%)'] = (
        100 * profanity_by_intent.Requests_with_token / profanity_by_intent.Requests
    )
    profanity_by_intent = profanity_by_intent.sort_values('Requests with token (%)')
    picture_table(profanity_by_intent.round(2), 'Offensive token distribution by intent')
    profanity_by_intent.to_csv(output_folder / 'profanity_by_intent.csv', index=False)

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(profanity_by_intent.warehouse_intent,
              profanity_by_intent['Requests with token (%)'])
    axis.set_xlabel('Requests containing the token (%)')
    axis.set_title('Offensive-language prevalence across warehouse intents')
    plt.tight_layout()
    fig.savefig(output_folder / 'profanity_distribution.png', dpi=180)
    plt.show()
    plt.close(fig)

    tag_review = retail_requests.loc[
        retail_requests.intent.isin(warehouse_intents),
        ['instruction', 'intent', 'tags']
    ].copy()
    tag_review['tags'] = tag_review['tags'].fillna('(missing)').astype(str)
    tag_review['contains_token'] = tag_review.instruction.str.contains(
        r'\bfucking\b', case=False, na=False, regex=True
    )
    tag_summary = tag_review.groupby('tags').contains_token.agg(
        Requests='size', Requests_with_token='sum'
    ).reset_index()
    tag_summary['Token prevalence (%)'] = (
        100 * tag_summary.Requests_with_token / tag_summary.Requests
    )
    tag_summary = tag_summary.sort_values('Requests_with_token', ascending=False)
    picture_table(tag_summary.round(2), 'Observed dataset tag combinations', rows=12)
    tag_summary.to_csv(output_folder / 'profanity_by_tag.csv', index=False)

    low = profanity_by_intent.iloc[0]
    high = profanity_by_intent.iloc[-1]
    discuss(f"The token occurs {int(profanity_counts.sum()):,} times in filtered text. "
            f"Request-level prevalence ranges from {low['Requests with token (%)']:.2f}% "
            f"({low.warehouse_intent}) to {high['Requests with token (%)']:.2f}% "
            f"({high.warehouse_intent}). The difference is "
            f"{high['Requests with token (%)']-low['Requests with token (%)']:.2f} percentage points. "
            "These results and the tag counts describe variation; they do not prove "
            "that a classifier uses the token as a shortcut. Interpret tag meanings "
            "using the dataset documentation.")

    from wordcloud import WordCloud
    visual_words = {word: frequency for word, frequency in warehouse_words.items()
                    if word != profanity_token}
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.imshow(WordCloud(width=1200, height=500, background_color='white',
                          random_state=random_seed).generate_from_frequencies(visual_words))
    axis.set_title('Warehouse request word cloud excluding the most frequent profanity')
    axis.axis('off')
    plt.tight_layout()
    fig.savefig(output_folder / 'wordcloud_without_profanity.png', dpi=180)
    plt.show()
    plt.close(fig)

    # --- Notebook code cell 13 ---
    warehouse_intents = sorted(warehouse_intents)
    intent_to_number = {intent:i for i,intent in enumerate(warehouse_intents)}

    def group_partitions(requests, groups):
        group_array = np.asarray(groups)
        all_labels = set(warehouse_intents)
        # Fixed order of candidate fold assignments; use only label coverage and group integrity.
        for number_folds in (7, 5):
            if len(np.unique(group_array)) < number_folds: continue
            for split_seed in [random_seed, random_seed+1, random_seed+2]:
                splitter=StratifiedGroupKFold(n_splits=number_folds,shuffle=True,random_state=split_seed)
                folds=[fold[1] for fold in splitter.split(requests,requests.warehouse_intent,group_array)]
                for test_fold in range(number_folds):
                    for validation_fold in range(number_folds):
                        if test_fold==validation_fold: continue
                        train_idx=np.concatenate([part for i,part in enumerate(folds) if i not in (test_fold,validation_fold)])
                        partitions=[requests.iloc[train_idx].copy(), requests.iloc[folds[validation_fold]].copy(), requests.iloc[folds[test_fold]].copy()]
                        if any(set(part.warehouse_intent)!=all_labels for part in partitions): continue
                        membership=[set(group_array[requests.index.get_indexer(part.index)]) for part in partitions]
                        assert all(not membership[i]&membership[j] for i in range(3) for j in range(i+1,3))
                        print('Split seed:',split_seed,'| folds:',number_folds,'| test/validation folds:',test_fold,validation_fold)
                        return partitions
        raise ValueError('Group constraints prevented every class appearing in the candidate partitions.')

    training_requests, validation_requests, testing_requests = group_partitions(warehouse_requests,warehouse_requests.normalized_request_text)
    partitions=[training_requests,validation_requests,testing_requests]
    split_counts=pd.DataFrame({name:part.warehouse_intent.value_counts() for name,part in zip(['Train','Validation','Test'],partitions)})
    picture_table(split_counts,'Split class counts')
    for name,part in zip(['train','validation','test'],partitions):
        part[['customer_request','warehouse_intent','normalized_request_text']].to_csv(output_folder/f'{name}_partition.csv',index=False)
    discuss(f"The split contains {len(training_requests):,} training, {len(validation_requests):,} validation and {len(testing_requests):,} test requests. All twelve labels occur in each partition, and group overlap is zero for exact normalised text. Similar paraphrases may still cross partitions; Section 10 tests this.")

    def metric_bundle(actual, predicted):
        return {'Accuracy':accuracy_score(actual,predicted),'Macro precision':precision_score(actual,predicted,labels=warehouse_intents,average='macro',zero_division=0),'Macro recall':recall_score(actual,predicted,labels=warehouse_intents,average='macro',zero_division=0),'Macro F1':f1_score(actual,predicted,labels=warehouse_intents,average='macro',zero_division=0),'Errors':int(np.sum(np.asarray(actual)!=np.asarray(predicted)))}

    # --- Notebook code cell 15 ---
    keyword_patterns = {
     'availability_online': r'availab|\bin stock\b|\bout of stock\b',
     'cancel_order': r'cancel|call off|stop my order',
     'change_order': r'change|modify|update|edit|\bchose\b|alter',
     'damaged_delivery': r'damag|broken|crush|shatter|crack|defect',
     'delivery_issue': r'issue|problem|delay|not (?:been )?deliver|never arriv',
     'delivery_time': r'when|how long|delivery date|delivery time|estimated|\beta\b',
     'exchange_product': r'exchange|swap|trade in',
     'missing_item': r'missing|incomplete|shortage|not all|one item absent',
     'return_product_online': r'\breturn\w*\b|send back',
     'track_delivery': r'track.*(?:parcel|package|shipment|delivery)|(?:parcel|package|shipment).*track|where.*(?:parcel|package|shipment)',
     'track_order': r'track.*order|order.*status|status.*order|replacement|where.*order',
     'wrong_item': r'wrong|incorrect|different item|not what i ordered'}
    # Strong issue-specific cues take priority over generic status words.
    keyword_priority=['damaged_delivery','missing_item','wrong_item','cancel_order','change_order','exchange_product','return_product_online','availability_online','track_delivery','track_order','delivery_time','delivery_issue']

    def keyword_route(request, fallback):
        for intent in keyword_priority:
            if re.search(keyword_patterns[intent],request.lower()): return intent
        return fallback


    def classical_router(model_name, representation, ngrams, strength, train):
        vectorizer=(CountVectorizer if representation=='BoW' else TfidfVectorizer)(ngram_range=(1,ngrams),max_features=5000,token_pattern=r'(?u)\b\w+\b')
        if model_name=='Naive Bayes': estimator=MultinomialNB(alpha=strength)
        elif model_name=='Logistic Regression': estimator=LogisticRegression(C=strength,max_iter=1000,random_state=random_seed)
        else: estimator=LinearSVC(C=strength,max_iter=5000,random_state=random_seed)
        fit_started = perf_counter()
        estimator.fit(vectorizer.fit_transform(train.normalized_request_text), train.warehouse_intent)
        fit_seconds = perf_counter() - fit_started
        return {'kind':'classical', 'vectorizer':vectorizer, 'model':estimator,
                'fit_seconds':fit_seconds}

    majority_label=training_requests.warehouse_intent.mode()[0]
    selected_routers={
        'Majority baseline':{'kind':'majority','fallback':majority_label},
        'Keyword baseline':{'kind':'keyword','fallback':majority_label}}
    validation_rows=[]; tuning_rows=[]
    for name,router in selected_routers.items():
        guesses=[keyword_route(text,majority_label) if router['kind']=='keyword' else majority_label for text in validation_requests.customer_request]
        validation_rows.append({'Model':name,'Settings':'No trained features',**metric_bundle(validation_requests.warehouse_intent,guesses)})

    for algorithm in ['Naive Bayes','Logistic Regression','Linear SVM']:
        for representation in ['BoW','TF-IDF']:
            experiment=algorithm+' / '+representation
            best_score=-1
            for ngram_max in [1,2]:
                for strength in ([.1,.5,1.] if algorithm=='Naive Bayes' else [.5,1.,2.]):
                    router=classical_router(algorithm,representation,ngram_max,strength,training_requests)
                    guesses=router['model'].predict(router['vectorizer'].transform(validation_requests.normalized_request_text))
                    scores=metric_bundle(validation_requests.warehouse_intent,guesses)
                    setting=f"ngram=(1,{ngram_max}), {'alpha' if algorithm=='Naive Bayes' else 'C'}={strength}"
                    tuning_rows.append({'Model':experiment,'Settings':setting,'Macro F1':scores['Macro F1']})
                    if scores['Macro F1']>best_score:
                        best_score=scores['Macro F1']; selected_routers[experiment]=router
                        best_row={'Model':experiment,'Settings':setting,**scores}
            validation_rows.append(best_row)
    classical_validation=pd.DataFrame(validation_rows).sort_values('Macro F1',ascending=False)
    picture_table(classical_validation.round(4),'Classical and lexical validation results')
    keyword_result=classical_validation.set_index('Model').loc['Keyword baseline']
    leading_classical=classical_validation.iloc[0]
    discuss(f"The keyword baseline achieves **{keyword_result.Accuracy:.2%} accuracy** and macro F1 {keyword_result['Macro F1']:.4f}. The highest validation score in this table is {leading_classical.Model}: {leading_classical['Macro F1']:.4f}. " + ('The keyword result supports a strong lexical shortcut explanation.' if keyword_result.Accuracy>=.90 else 'The rules are substantially weaker than learned models, but their performance indicates useful lexical cues; they do not fully explain the high learned-model scores.'))

    # --- Notebook code cell 17 ---
    # Training-only vocabulary; preserve words, word order and negation.
    def raw_tokens(request): return re.findall(r"\b\w+(?:['’]\w+)?\b",str(request).lower())

    def build_request_vocabulary(train):
        counts=Counter(token for request in train.customer_request for token in raw_tokens(request))
        vocabulary={token:i+3 for i,(token,_) in enumerate(counts.most_common(9997))}
        length=max(3,int(np.ceil(np.quantile([len(raw_tokens(request)) for request in train.customer_request],.95))))
        return vocabulary,length

    def encode_requests(texts,vocabulary,length,causal=False):
        encoded=np.zeros((len(texts),length+int(causal)),dtype=np.int64)
        for row,request in enumerate(texts):
            tokens=[vocabulary.get(word,1) for word in raw_tokens(request)[:length]] or [1]
            if causal: tokens.append(2)  # label-query token, not the true label
            encoded[row,:len(tokens)]=tokens
        return torch.from_numpy(encoded)

    def encode_intents(labels): return torch.tensor([intent_to_number[label] for label in labels])

    def decode_intents(numbers): return np.asarray(warehouse_intents)[numbers]

    class WarehouseNetwork(nn.Module):
        def __init__(self, architecture, vocabulary_size, length, width=64, blocks=1, kernel=3, filters=64):
            super().__init__(); self.architecture=architecture
            self.embedding=nn.Embedding(vocabulary_size,width,padding_idx=0)
            if architecture=='CNN':
                self.cnn_padding = ((kernel - 1) // 2, kernel // 2)
                self.context = nn.Conv1d(width, filters, kernel, padding=0)
                features = filters
            elif architecture=='BiLSTM':
                self.context=nn.LSTM(width,64,batch_first=True,bidirectional=True); features=128
            else:
                self.positions=nn.Embedding(length+1,width)
                encoder_layer=nn.TransformerEncoderLayer(width,4,2*width,dropout=.2,batch_first=True)
                self.context=nn.TransformerEncoder(encoder_layer,blocks,enable_nested_tensor=False); features=width
            self.head=nn.Sequential(nn.Linear(features,64),nn.ReLU(),nn.Dropout(.3),nn.Linear(64,len(warehouse_intents)))

        def forward(self, token_ids):
            keep=token_ids.ne(0); embedded=self.embedding(token_ids)
            if self.architecture=='CNN':
                padded_embeddings = nn.functional.pad(embedded.transpose(1, 2), self.cnn_padding)
                features = self.context(padded_embeddings).relu()
                summary=features.masked_fill(~keep[:,None,:],-1e9).amax(dim=2)
            elif self.architecture=='BiLSTM':
                packed=pack_padded_sequence(embedded,keep.sum(1).cpu(),batch_first=True,enforce_sorted=False)
                _,(hidden,_)=self.context(packed); summary=torch.cat([hidden[-2],hidden[-1]],dim=1)
            else:
                embedded=embedded+self.positions(torch.arange(token_ids.shape[1],device=token_ids.device))
                if self.architecture=='Causal classifier':
                    causal_mask=torch.ones(token_ids.shape[1],token_ids.shape[1],dtype=torch.bool,device=token_ids.device).triu(1)
                else: causal_mask=None
                features=self.context(embedded,mask=causal_mask,src_key_padding_mask=~keep)
                if causal_mask is not None:
                    summary=features[torch.arange(len(token_ids),device=token_ids.device),keep.sum(1)-1]
                else: summary=(features*keep.unsqueeze(-1)).sum(1)/keep.sum(1,keepdim=True)
            return self.head(summary)

    @torch.inference_mode()
    def predict_token_ids(network, encoded, device):
        network.eval()
        return np.concatenate([network(batch.to(device)).argmax(1).cpu().numpy() for batch in encoded.split(inference_batch)])


    def train_neural(architecture, settings, train, validation, vocabulary, length, seed, epochs=15):
        set_seed(seed)
        causal=architecture=='Causal classifier'
        train_ids=encode_requests(train.customer_request.tolist(),vocabulary,length,causal)
        val_ids=encode_requests(validation.customer_request.tolist(),vocabulary,length,causal)
        train_targets=encode_intents(train.warehouse_intent)
        batches=DataLoader(TensorDataset(train_ids,train_targets),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed))
        network=WarehouseNetwork(architecture,len(vocabulary)+3,length,**settings).to(training_device)
        optimizer=torch.optim.Adam(network.parameters(),lr=.001)
        best_score=-1; stale_epochs=0; history=[]; start=perf_counter()
        for epoch in range(epochs):
            network.train(); loss_total=0
            for token_batch,label_batch in batches:
                optimizer.zero_grad(); loss=nn.functional.cross_entropy(network(token_batch.to(training_device)),label_batch.to(training_device))
                loss.backward(); optimizer.step(); loss_total+=loss.item()*len(token_batch)
            guesses=decode_intents(predict_token_ids(network,val_ids,training_device))
            score=f1_score(validation.warehouse_intent,guesses,labels=warehouse_intents,average='macro',zero_division=0)
            history.append({'Epoch':epoch+1,'Train loss':loss_total/len(train),'Validation Macro F1':score})
            if score>best_score:
                best_score=score; best_state={key:value.detach().cpu().clone() for key,value in network.state_dict().items()}; stale_epochs=0
            else: stale_epochs+=1
            if stale_epochs>=3: break
        network.load_state_dict(best_state); network.cpu().eval()
        router={'kind':'neural','model':network,'architecture':architecture,'vocabulary':vocabulary,'length':length}
        return router, best_score, pd.DataFrame(history), perf_counter()-start


    def predict_batch(router,texts):
        if router['kind']=='classical':
            return router['model'].predict(router['vectorizer'].transform([normalize_request(text) for text in texts]))
        if router['kind']=='neural':
            ids=encode_requests(texts,router['vocabulary'],router['length'],router['architecture']=='Causal classifier')
            return decode_intents(predict_token_ids(router['model'],ids,torch.device('cpu')))
        if router['kind']=='keyword': return np.asarray([keyword_route(text,router['fallback']) for text in texts])
        return np.repeat(router['fallback'],len(texts))

    request_vocabulary,sequence_length=build_request_vocabulary(training_requests)
    print('Training vocabulary:',len(request_vocabulary),'| Sequence length:',sequence_length)
    neural_grid={'CNN':[{'kernel':k,'filters':f} for k in [2,3,5] for f in [64,128]],'BiLSTM':[{}], 'Transformer':[{'width':w,'blocks':b} for w in [32,64] for b in [1,2]],'Causal classifier':[{'width':64,'blocks':1}]}
    neural_choices={}; seed_routers={}; seed_rows=[]
    for architecture,settings_list in neural_grid.items():
        best_score=-1
        for settings in settings_list:
            router,score,history,seconds=train_neural(architecture,settings,training_requests,validation_requests,request_vocabulary,sequence_length,random_seed)
            print(architecture,settings,'validation F1:',round(score,4),flush=True)
            tuning_rows.append({'Model':architecture,'Settings':json.dumps(settings),'Macro F1':score})
            if score>best_score:
                best_score=score; chosen_settings=settings.copy(); selected_routers[architecture]=router; chosen_history=history; chosen_seconds=seconds
        neural_choices[architecture]=chosen_settings
        seed_routers[(architecture,random_seed)]=selected_routers[architecture]
        validation_guesses=predict_batch(selected_routers[architecture],validation_requests.customer_request.tolist())
        validation_rows.append({'Model':architecture,'Settings':json.dumps(chosen_settings),**metric_bundle(validation_requests.warehouse_intent,validation_guesses)})
        seed_rows.append({'Model':architecture,'Seed':random_seed,'Validation Macro F1':best_score,'Training seconds':chosen_seconds})
        chosen_history.set_index('Epoch')[['Validation Macro F1']].plot(title=architecture+' selected learning curve'); plt.ylabel('Macro F1'); plt.show()
        for seed in neural_seeds[1:]:
            router,score,_,seconds=train_neural(architecture,chosen_settings,training_requests,validation_requests,request_vocabulary,sequence_length,seed)
            seed_routers[(architecture,seed)]=router; seed_rows.append({'Model':architecture,'Seed':seed,'Validation Macro F1':score,'Training seconds':seconds})
            print(architecture,'seed',seed,'validation F1:',round(score,4),flush=True)

    tuning_table=pd.DataFrame(tuning_rows)
    validation_table=pd.DataFrame(validation_rows).sort_values('Macro F1',ascending=False).reset_index(drop=True)
    tuning_table.to_csv(output_folder/'validation_grid.csv',index=False)
    picture_table(validation_table[['Model','Settings','Macro F1']].round(4),'Selected settings from validation')
    display(tuning_table.round(4))
    validation_table.to_csv(output_folder/'validation_selected.csv',index=False)
    discuss(f"The selected validation winner is **{validation_table.iloc[0].Model}** (macro F1 {validation_table.iloc[0]['Macro F1']:.4f}). {len(tuning_table)} grid candidates were assessed without test feedback. Settings were fixed before testing; seed 100 is the primary comparison, not the best of five runs.")

    # --- Notebook code cell 19 ---
    try:
        cpu_description=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    except (OSError,StopIteration): cpu_description=platform.processor() or platform.machine()
    print('Benchmark CPU:',cpu_description,'| Threads:',cpu_threads,'| Batch:',inference_batch,'| Repeats: 3')

    def predict_partition(router,texts):
        return np.concatenate([predict_batch(router,texts[start:start+inference_batch]) for start in range(0,len(texts),inference_batch)])

    def timed_cpu_predictions(router,texts):
        with threadpool_limits(limits=cpu_threads):
            predict_batch(router,texts[:inference_batch])
            timings=[]
            for _ in range(3):
                start=perf_counter(); guesses=predict_partition(router,texts); timings.append(perf_counter()-start)
        return guesses,1000*np.median(timings)/len(texts)

    test_texts=testing_requests.customer_request.tolist(); test_truth=testing_requests.warehouse_intent.to_numpy()
    test_predictions={}; test_rows=[]
    for name,router in selected_routers.items():
        guesses,latency=timed_cpu_predictions(router,test_texts); test_predictions[name]=guesses
        test_rows.append({'Model':name,**metric_bundle(test_truth,guesses),'CPU ms/request':latency})
    test_table=pd.DataFrame(test_rows).sort_values('Macro F1',ascending=False).reset_index(drop=True)
    display(test_table.round(4)); picture_table(test_table.round(4),'Primary holdout results')
    test_table.to_csv(output_folder/'test_metrics.csv',index=False)
    prediction_table=testing_requests[['customer_request','warehouse_intent','normalized_request_text']].reset_index(drop=True).copy()
    for name,guesses in test_predictions.items(): prediction_table[name]=guesses
    prediction_table.to_csv(output_folder/'test_predictions.csv',index=False)
    for _,row in test_table.iterrows():
        discuss(f"**{row.Model}:** macro F1 {row['Macro F1']:.4f}, accuracy {row.Accuracy:.2%}, {int(row.Errors)} errors out of {len(test_truth):,}; median CPU latency {row['CPU ms/request']:.3f} ms/request.")
    fig,axis=plt.subplots(figsize=(10,6)); axis.barh(test_table.Model,test_table['Macro F1'],color='steelblue'); axis.invert_yaxis(); axis.bar_label(axis.containers[0],fmt='%.3f'); axis.set_xlim(0,1.08); axis.set_xlabel('Macro F1'); axis.set_title('Full held-out comparison'); plt.tight_layout(); plt.show(); plt.close(fig)

    # All repeat-seed models were trained before any test evaluation.
    for row in seed_rows:
        router=seed_routers[(row['Model'],row['Seed'])]
        guesses=predict_partition(router,test_texts)
        row['Test Macro F1']=metric_bundle(test_truth,guesses)['Macro F1']
    seed_table=pd.DataFrame(seed_rows)
    seed_summary=seed_table.groupby('Model').agg(Seeds=('Seed','count'),Validation_mean=('Validation Macro F1','mean'),Validation_sd=('Validation Macro F1','std'),Test_mean=('Test Macro F1','mean'),Test_sd=('Test Macro F1','std')).reset_index()
    assert seed_summary.Seeds.eq(5).all()
    picture_table(seed_summary.round(4),'Five-seed mean and sample SD')
    seed_table.to_csv(output_folder/'five_seed_runs.csv',index=False)
    for _,row in seed_summary.iterrows(): discuss(f"{row.Model}: test macro F1 **{row.Test_mean:.4f} ± {row.Test_sd:.4f}** across {int(row.Seeds)} seeds; the SD describes training variability, not sampling uncertainty.")

    # --- Notebook code cell 21 ---
    confidence_routers = ['Logistic Regression / TF-IDF', 'CNN']
    confidence_edges = np.linspace(0, 1, 11)
    confidence_thresholds = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    calibration_rows, reliability_rows, threshold_rows = [], [], []

    def heldout_probabilities(router, texts):
        if router['kind'] == 'classical':
            normalized = [normalize_request(text) for text in texts]
            vectors = router['vectorizer'].transform(normalized)
            estimator = router['model']
            return estimator.predict_proba(vectors), np.asarray(estimator.classes_)

        network = router['model'].cpu().eval()
        encoded = encode_requests(texts, router['vocabulary'], router['length'],
                                  router['architecture'] == 'Causal classifier')
        with torch.inference_mode():
            probability_batches = [
                torch.softmax(network(batch), dim=1).cpu().numpy()
                for batch in encoded.split(inference_batch)
            ]
        return np.concatenate(probability_batches), np.asarray(warehouse_intents)

    fig, axis = plt.subplots(figsize=(8, 6))
    axis.plot([0, 1], [0, 1], '--', color='grey', label='Perfect calibration')

    for model_name in confidence_routers:
        probabilities, label_order = heldout_probabilities(
            selected_routers[model_name], test_texts
        )
        confidence = probabilities.max(axis=1)
        predicted = label_order[probabilities.argmax(axis=1)]
        correct = predicted == test_truth
        assert np.array_equal(predicted, test_predictions[model_name])

        bin_number = np.clip(np.digitize(confidence, confidence_edges) - 1, 0, 9)
        calibration_error = 0.0
        plot_confidence, plot_accuracy = [], []
        for bin_id in range(10):
            members = bin_number == bin_id
            bin_count = int(members.sum())
            if not bin_count:
                continue
            mean_confidence = float(confidence[members].mean())
            observed_accuracy = float(correct[members].mean())
            calibration_error += (bin_count / len(test_truth)) * abs(
                mean_confidence - observed_accuracy
            )
            reliability_rows.append({
                'Model': model_name, 'Bin lower': confidence_edges[bin_id],
                'Bin upper': confidence_edges[bin_id + 1], 'Requests': bin_count,
                'Mean confidence': mean_confidence, 'Accuracy': observed_accuracy
            })
            plot_confidence.append(mean_confidence)
            plot_accuracy.append(observed_accuracy)
        calibration_rows.append({
            'Model': model_name, 'ECE': calibration_error,
            'Mean confidence': confidence.mean(), 'Accuracy': correct.mean()
        })
        axis.plot(plot_confidence, plot_accuracy, 'o-', label=model_name)

        for threshold in confidence_thresholds:
            accepted = confidence >= threshold
            accepted_count = int(accepted.sum())
            threshold_rows.append({
                'Model': model_name, 'Threshold': threshold,
                'Automated requests': accepted_count,
                'Human review': len(test_truth) - accepted_count,
                'Coverage (%)': 100 * accepted.mean(),
                'Automated accuracy (%)': (
                    100 * correct[accepted].mean() if accepted_count else np.nan
                )
            })

    axis.set(xlabel='Mean predicted confidence', ylabel='Observed accuracy',
             title='Held-out reliability diagram', xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    plt.tight_layout()
    fig.savefig(output_folder / 'reliability_diagram.png', dpi=200)
    plt.show()
    plt.close(fig)

    calibration_table = pd.DataFrame(calibration_rows)
    reliability_table = pd.DataFrame(reliability_rows)
    confidence_table = pd.DataFrame(threshold_rows)
    picture_table(calibration_table.round(4), 'Calibration comparison (lower ECE is better)')
    picture_table(confidence_table.round(2), 'Confidence thresholds and human review')
    calibration_table.to_csv(output_folder / 'calibration_metrics.csv', index=False)
    reliability_table.to_csv(output_folder / 'reliability_bins.csv', index=False)
    confidence_table.to_csv(output_folder / 'confidence_thresholds.csv', index=False)

    for _, row in calibration_table.iterrows():
        discuss(f"{row.Model}: ECE {row.ECE:.4f}, mean confidence "
                f"{row['Mean confidence']:.2%}, accuracy {row.Accuracy:.2%}.")

    # --- Notebook code cell 23 ---
    import joblib

    model_folder = output_folder / 'trained_models'
    model_folder.mkdir(exist_ok=True)
    resource_rows = []
    neural_fit_times = pd.DataFrame(seed_rows).query('Seed == @random_seed').set_index('Model')

    for model_name, router in selected_routers.items():
        if router['kind'] not in ('classical', 'neural'):
            continue
        file_stem = re.sub(r'[^a-zA-Z0-9]+', '_', model_name).strip('_')
        if router['kind'] == 'classical':
            estimator = router['model']
            # Count fitted decision coefficients or NB log-probabilities.
            if hasattr(estimator, 'coef_'):
                parameter_count = estimator.coef_.size + estimator.intercept_.size
            else:
                parameter_count = estimator.feature_log_prob_.size + estimator.class_log_prior_.size
            training_seconds = router['fit_seconds']
            fit_device = 'CPU'
            model_path = model_folder / (file_stem + '.joblib')
            joblib.dump({'vectorizer': router['vectorizer'], 'model': estimator},
                        model_path, compress=0)
        else:
            network = router['model']
            parameter_count = sum(parameter.numel() for parameter in network.parameters()
                                  if parameter.requires_grad)
            training_seconds = neural_fit_times.loc[model_name, 'Training seconds']
            fit_device = str(training_device)
            model_path = model_folder / (file_stem + '.pt')
            torch.save({
                'state_dict': network.state_dict(), 'architecture': model_name,
                'settings': neural_choices[model_name],
                'vocabulary': router['vocabulary'], 'length': router['length'],
                'labels': warehouse_intents,
                'vocabulary_size': len(router['vocabulary']) + 3
            }, model_path)
        metrics = test_table.set_index('Model').loc[model_name]
        resource_rows.append({
            'Model': model_name, 'Training device': fit_device,
            'Train seconds': training_seconds, 'Parameters': int(parameter_count),
            'Saved size (MiB)': model_path.stat().st_size / (1024 ** 2),
            'CPU ms/request': metrics['CPU ms/request'], 'Macro F1': metrics['Macro F1']
        })

    resource_table = pd.DataFrame(resource_rows).sort_values('Macro F1', ascending=False)
    picture_table(resource_table.round(4), 'Training, storage and inference comparison')
    resource_table.to_csv(output_folder / 'model_resources.csv', index=False)

    # --- Notebook code cell 25 ---
    # Fixed-label confusion counts permit efficient bootstrap scoring.
    test_codes=np.array([intent_to_number[label] for label in test_truth])
    cluster_ids=pd.factorize(testing_requests.normalized_request_text)[0]
    cluster_count=int(cluster_ids.max())+1
    bootstrap_draws=np.random.default_rng(random_seed).multinomial(cluster_count,np.full(cluster_count,1/cluster_count),size=bootstrap_resamples).astype(np.float32)

    def bootstrap_metrics(predictions):
        class_count=len(warehouse_intents); predicted_codes=np.array([intent_to_number[label] for label in predictions])
        group_confusions=np.zeros((cluster_count,class_count,class_count),dtype=np.float32)
        np.add.at(group_confusions,(cluster_ids,test_codes,predicted_codes),1)
        matrices=(bootstrap_draws@group_confusions.reshape(cluster_count,-1)).reshape(-1,class_count,class_count)
        diagonals=np.diagonal(matrices,axis1=1,axis2=2)
        accuracy=diagonals.sum(1)/matrices.sum((1,2))
        denominator=matrices.sum(1)+matrices.sum(2)
        macro_f1=np.divide(2*diagonals,denominator,out=np.zeros_like(diagonals),where=denominator>0).mean(1)
        return accuracy,macro_f1

    bootstrap_scores={name:bootstrap_metrics(predictions) for name,predictions in test_predictions.items()}
    interval_rows=[]
    for name,(accuracy,macro_f1) in bootstrap_scores.items():
        accuracy_low,accuracy_high=np.quantile(accuracy,[.025,.975]); f1_low,f1_high=np.quantile(macro_f1,[.025,.975])
        interval_rows.append({'Model':name,'Accuracy low':accuracy_low,'Accuracy high':accuracy_high,'F1 low':f1_low,'F1 high':f1_high})
    interval_table=pd.DataFrame(interval_rows).merge(test_table[['Model','Accuracy','Macro F1']],on='Model')
    picture_table(interval_table.round(4),'95 percent group bootstrap intervals'); interval_table.to_csv(output_folder/'bootstrap_intervals.csv',index=False)

    cnn_correct=test_predictions['CNN']==test_truth
    paired_rows=[]
    for name,guesses in test_predictions.items():
        if name=='CNN' or name.endswith('baseline'): continue
        other_correct=guesses==test_truth
        cnn_only=int((cnn_correct&~other_correct).sum()); other_only=int((~cnn_correct&other_correct).sum())
        raw_p=binomtest(cnn_only,cnn_only+other_only,.5).pvalue if cnn_only+other_only else 1.
        gap=bootstrap_scores['CNN'][1]-bootstrap_scores[name][1]
        paired_rows.append({'Comparator':name,'CNN only correct':cnn_only,'Other only correct':other_only,'p raw':raw_p,'F1 gap low':np.quantile(gap,.025),'F1 gap high':np.quantile(gap,.975)})
    paired_table=pd.DataFrame(paired_rows).sort_values('p raw').reset_index(drop=True)
    paired_table['p Holm']=np.minimum(1,np.maximum.accumulate(paired_table['p raw'].to_numpy()*(len(paired_table)-np.arange(len(paired_table)))))
    paired_table['Reject at 0.05']=paired_table['p Holm']<.05
    paired_display = paired_table.copy()
    for column in ['p raw', 'p Holm']:
        paired_display[column] = paired_table[column].map(
            lambda value: f'{value:.3e}' if 0 < value < 0.0001 else f'{value:.4f}'
        )
    for column in ['F1 gap low', 'F1 gap high']:
        paired_display[column] = paired_table[column].map(lambda value: f'{value:.4f}')
    picture_table(paired_display, 'Exact McNemar with Holm correction')
    display(paired_display)
    paired_table.to_csv(output_folder/'mcnemar_holm.csv',index=False)

    # Select the LR representation by validation, never by test performance.
    logistic_name=validation_table[validation_table.Model.str.startswith('Logistic Regression')].iloc[0].Model
    comparison=paired_table.set_index('Comparator').loc[logistic_name]
    cnn_result=test_table.set_index('Model').loc['CNN']; logistic_result=test_table.set_index('Model').loc[logistic_name]
    cnn_interval=interval_table.set_index('Model').loc['CNN']; lr_interval=interval_table.set_index('Model').loc[logistic_name]
    conclusion=('The difference in correctness is statistically detectable under this test.' if comparison['Reject at 0.05'] else 'No statistically detectable correctness difference was established; this does not demonstrate equivalence.')
    discuss(f"CNN F1 {cnn_result['Macro F1']:.4f} (95% interval {cnn_interval['F1 low']:.4f}–{cnn_interval['F1 high']:.4f}) versus {logistic_name} {logistic_result['Macro F1']:.4f} ({lr_interval['F1 low']:.4f}–{lr_interval['F1 high']:.4f}). CNN alone is correct on {comparison['CNN only correct']} cases and LR alone on {comparison['Other only correct']}. Holm-adjusted p = {comparison['p Holm']:.4g}; paired F1-gap interval {comparison['F1 gap low']:.4f} to {comparison['F1 gap high']:.4f}. {conclusion}")

    # --- Notebook code cell 27 ---
    synonyms={'package':'parcel','parcel':'package','item':'product','items':'products','products':'items','product':'item','broken':'damaged','cancel':'call off','exchange':'swap','missing':'absent','received':'got','purchase':'order','shipment':'consignment'}

    def synonym_variant(request):
        return re.sub(r'\b('+'|'.join(synonyms)+r')\b',lambda match:synonyms[match.group().lower()],request,flags=re.I)

    def typo_variant(request,rng):
        candidates=[match for match in re.finditer(r'\b[a-zA-Z]{5,}\b',request) if match.group().lower() not in {'never','cannot'}]
        if not candidates: return request
        match=candidates[int(rng.integers(len(candidates)))]; word=match.group()
        positions=[i for i in range(1,len(word)-2) if word[i]!=word[i+1]]
        if not positions: return request
        position=positions[int(rng.integers(len(positions)))]; misspelled=word[:position]+word[position+1]+word[position]+word[position+2:]
        return request[:match.start()]+misspelled+request[match.end():]

    perturbation_rng=np.random.default_rng(random_seed)
    perturbed_sets={'Synonyms':[synonym_variant(text) for text in test_texts],'Typos':[typo_variant(text,perturbation_rng) for text in test_texts]}
    robustness_rows=[]
    for variant,texts in perturbed_sets.items():
        changed=np.array(texts)!=np.array(test_texts)
        print(variant,'changed',int(changed.sum()),'of',len(texts),'requests')
        for name,router in selected_routers.items():
            guesses=predict_partition(router,texts)
            score=metric_bundle(test_truth,guesses)['Macro F1']
            original=test_table.set_index('Model').loc[name,'Macro F1']
            robustness_rows.append({'Model':name,'Perturbation':variant,'Changed rows':int(changed.sum()),'Clean F1':original,'Perturbed F1':score,'F1 drop':original-score})
    robustness_table=pd.DataFrame(robustness_rows)
    picture_table(robustness_table.round(4),'Robustness on common test records'); robustness_table.to_csv(output_folder/'robustness.csv',index=False)
    for variant,rows in robustness_table.groupby('Perturbation'):
        sensitive=rows[rows.Model.isin(['CNN',logistic_name,'BiLSTM','Transformer','Causal classifier'])].sort_values('F1 drop',ascending=False).iloc[0]
        discuss(f"{variant}: {sensitive.Model} has the largest F1 decline among the five principal models ({sensitive['F1 drop']*100:.2f} percentage points). These controlled edits probe lexical dependence; manual checks and genuine tickets are still required.")

    # --- Notebook code cell 28 ---
    def similarity_groups(normalized_texts,threshold=.80):
        unique_texts,inverse=np.unique(normalized_texts,return_inverse=True)
        vectors=TfidfVectorizer(ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b',dtype=np.float32).fit_transform(unique_texts)
        edge_rows=[]; edge_columns=[]
        for start in range(0,len(unique_texts),256):
            similarities=(vectors[start:start+256]@vectors.T).tocoo()
            left=similarities.row+start; right=similarities.col
            keep=(similarities.data>threshold)&(left<right)
            edge_rows.extend(left[keep]); edge_columns.extend(right[keep])
        graph=coo_matrix((np.ones(len(edge_rows)),(np.asarray(edge_rows,dtype=int),np.asarray(edge_columns,dtype=int))),shape=(len(unique_texts),len(unique_texts))).tocsr()
        _,components=connected_components(graph,directed=False)
        return components[inverse],len(edge_rows)

    near_groups,near_edges=similarity_groups(warehouse_requests.normalized_request_text.to_numpy())
    near_counts=pd.Series(near_groups).value_counts()
    original_train_groups=set(near_groups[training_requests.index]); original_test_groups=near_groups[testing_requests.index]
    residual_overlap=np.isin(original_test_groups,list(original_train_groups)).mean()
    discuss(f"Cosine grouping creates {len(near_counts):,} connected groups from {near_edges:,} links; the largest group contains {near_counts.max():,} rows. **{residual_overlap:.2%}** of the original test rows share a near-duplicate component with training. The original exact-group split therefore {'still permits substantial residual overlap' if residual_overlap>.10 else 'has limited overlap by this particular similarity measure'}. This is evidence about template dependence, not semantic equivalence.")

    hard_rows=[]; hard_predictions={}
    try:
        hard_train,hard_validation,hard_test=group_partitions(warehouse_requests,near_groups)
    except ValueError as error:
        print('Near-duplicate stress experiment cannot be stratified:',error)
    else:
        print('Hard split sizes:',[len(part) for part in [hard_train,hard_validation,hard_test]])
        hard_vocab,hard_length=build_request_vocabulary(hard_train)
        hard_routers={'Logistic Regression / BoW (fixed)':classical_router('Logistic Regression','BoW',2,1.,hard_train)}
        fixed_architectures={'CNN':{'kernel':3,'filters':64},'BiLSTM':{},'Transformer':{'width':64,'blocks':1},'Causal classifier':{'width':64,'blocks':1}}
        for architecture,settings in fixed_architectures.items():
            router,score,_,_=train_neural(architecture,settings,hard_train,hard_validation,hard_vocab,hard_length,random_seed)
            hard_routers[architecture+' (fixed)']=router
        for name,router in hard_routers.items():
            guesses,latency=timed_cpu_predictions(router,hard_test.customer_request.tolist())
            hard_predictions[name]=guesses
            hard_rows.append({'Model':name,**metric_bundle(hard_test.warehouse_intent,guesses),'CPU ms/request':latency})
        hard_table=pd.DataFrame(hard_rows).sort_values('Macro F1',ascending=False)
        picture_table(hard_table.round(4),'Near duplicate separated holdout')
        hard_table.to_csv(output_folder/'near_duplicate_metrics.csv',index=False)
        for _,row in hard_table.iterrows(): discuss(f"{row.Model}: macro F1 {row['Macro F1']:.4f}, {int(row.Errors)} errors of {len(hard_test):,} on the more demanding grouped test.")

    # --- Notebook code cell 31 ---
    principal_models=[logistic_name,'CNN','BiLSTM','Transformer','Causal classifier']
    for name in principal_models:
        print('\n',name,'\n',classification_report(test_truth,test_predictions[name],labels=warehouse_intents,zero_division=0))
        if name in [logistic_name,'CNN']:
            matrix=confusion_matrix(test_truth,test_predictions[name],labels=warehouse_intents)
            fig,axis=plt.subplots(figsize=(10,8)); image=axis.imshow(matrix,cmap='Blues')
            axis.set_xticks(range(len(warehouse_intents)),warehouse_intents,rotation=70,ha='right'); axis.set_yticks(range(len(warehouse_intents)),warehouse_intents)
            for (row,column),value in np.ndenumerate(matrix): axis.text(column,row,str(value),ha='center',va='center',fontsize=8,color='white' if value>matrix.max()/2 else 'black')
            fig.colorbar(image,ax=axis); axis.set_title(name+' confusion matrix'); axis.set_xlabel('Predicted'); axis.set_ylabel('Actual'); plt.tight_layout(); plt.show(); plt.close(fig)

    tracking_labels={'track_order','track_delivery'}
    neighbor_vectorizer=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),max_features=15000)
    neighbor_training=neighbor_vectorizer.fit_transform(training_requests.customer_request)
    tracking_rows=[]
    for name in [logistic_name,'CNN']:
        predicted=test_predictions[name]
        for index in np.flatnonzero(np.isin(test_truth,list(tracking_labels))&np.isin(predicted,list(tracking_labels))&(test_truth!=predicted)):
            request=test_texts[index]
            similarities=(neighbor_vectorizer.transform([request])@neighbor_training.T).toarray()[0]
            nearest=np.argsort(-similarities)[:2]
            shipment_cue=bool(re.search(r'\b(parcel|package|shipment|courier|carrier|delivery|tracking number)\b',request,re.I))
            order_cue=bool(re.search(r'\b(order|replacement|purchase|order status)\b',request,re.I))
            if shipment_cue==order_cue: assessment='Candidate ambiguity: both or neither cue'
            else:
                cue_label='track_delivery' if shipment_cue else 'track_order'
                assessment='Possible annotation ambiguity' if cue_label==predicted[index] else 'Possible model error'
            neighbors=training_requests.iloc[nearest]
            tracking_rows.append({'Model':name,'Request':request,'Actual':test_truth[index],'Predicted':predicted[index],'Triage':assessment,'Nearest 1':neighbors.iloc[0].customer_request,'Label 1':neighbors.iloc[0].warehouse_intent,'Cosine 1':round(float(similarities[nearest[0]]),3),'Nearest 2':neighbors.iloc[1].customer_request,'Label 2':neighbors.iloc[1].warehouse_intent,'Cosine 2':round(float(similarities[nearest[1]]),3)})
    tracking_analysis=pd.DataFrame(tracking_rows)
    if not tracking_analysis.empty:
        display(tracking_analysis); tracking_analysis.to_csv(output_folder/'tracking_neighbor_audit.csv',index=False)
        print(tracking_analysis.groupby(['Model','Triage']).size().to_string())
        discuss(f"There are {len(tracking_analysis)} model-case tracking confusions across LR and CNN. The cue and neighbour evidence identifies potential annotation overlap, but a manual audit is necessary before calling any case a reference-label error. Do not silently relabel these records.")
    else: print('No held-out LR/CNN tracking-to-tracking confusions in this run.')

    def route_label(intent): return 'tracking_queue' if intent in tracking_labels else intent
    routing_rows=[]
    for name in principal_models:
        predicted=test_predictions[name]; merged_actual=list(map(route_label,test_truth)); merged_predicted=list(map(route_label,predicted))
        routing_rows.append({'Model':name,'Intent errors':int((predicted!=test_truth).sum()),'Queue errors':int(np.sum(np.asarray(merged_actual)!=np.asarray(merged_predicted))),'Queue accuracy':accuracy_score(merged_actual,merged_predicted)})
    routing_table=pd.DataFrame(routing_rows); picture_table(routing_table.round(4),'Shared tracking queue scenario')
    discuss(f"Combining the two tracking intents at the routing layer avoids {int((routing_table['Intent errors']-routing_table['Queue errors']).sum())} model-case misroutes across the five principal models on this test. This is a separate routing scenario, not an improvement in the original twelve-class classifier. The original text should remain available to a human agent.")

    # --- Notebook code cell 34 ---
    from pyspark.sql import SparkSession
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF, StringIndexer
    from pyspark.ml.classification import LogisticRegression as SparkLogisticRegression
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator

    spark_session = (SparkSession.builder.appName('M508C-Warehouse-NLP')
                     .master('local[2]').config('spark.sql.shuffle.partitions', '4')
                     .getOrCreate())
    spark_session.sparkContext.setLogLevel('ERROR')
    print('Spark version:', spark_session.version, '| Mode:', spark_session.sparkContext.master)

    def spark_text_frame(pandas_rows, text_column, label_column):
        frame = pandas_rows[[text_column, label_column]].dropna()
        rows = [(str(text), str(label)) for text, label in frame.itertuples(index=False, name=None)]
        return spark_session.createDataFrame(rows, ['text', 'intent']).repartition(4)

    def spark_pipeline():
        tokenizer = Tokenizer(inputCol='text', outputCol='tokens')
        stop_words = sorted(set(StopWordsRemover.loadDefaultStopWords('english'))
                            - {'no', 'not', 'nor', 'never', 'cannot'})
        remover = StopWordsRemover(inputCol='tokens', outputCol='filtered',
                                  stopWords=stop_words)
        hashing = HashingTF(inputCol='filtered', outputCol='tf', numFeatures=4096)
        idf = IDF(inputCol='tf', outputCol='features')
        indexer = StringIndexer(inputCol='intent', outputCol='label')
        learner = SparkLogisticRegression(featuresCol='features', labelCol='label',
                                         maxIter=25, regParam=0.01)
        return Pipeline(stages=[tokenizer, remover, hashing, idf, indexer, learner])

    def measured_spark_run(training_frame, test_frame, task_name, fraction):
        training_frame = training_frame.cache()
        test_frame = test_frame.cache()
        try:
            # Materialise data before timing so Spark's lazy evaluation is respected.
            train_count = training_frame.count()
            test_count = test_frame.count()
            started = perf_counter()
            fitted = spark_pipeline().fit(training_frame)
            training_seconds = perf_counter() - started
            started = perf_counter()
            predictions = fitted.transform(test_frame).select('label', 'prediction')
            evaluated = predictions.collect()
            prediction_seconds = perf_counter() - started
            actual = np.asarray([row.label for row in evaluated])
            predicted = np.asarray([row.prediction for row in evaluated])
            return {
                'Task': task_name, 'Training fraction (%)': 100 * fraction,
                'Train rows': train_count, 'Test rows': test_count,
                'Accuracy': accuracy_score(actual, predicted),
                'Macro F1': f1_score(actual, predicted, average='macro',
                                    labels=np.unique(actual), zero_division=0),
                'Fit seconds': training_seconds,
                'Predict + collect seconds': prediction_seconds
            }
        finally:
            training_frame.unpersist()
            test_frame.unpersist()

    # Same 12-class train/test partition as scikit-learn;
    # use the same cleaned text to reduce differences due to preprocessing.
    spark_warehouse_train = spark_text_frame(
        training_requests, 'normalized_request_text', 'warehouse_intent'
    )
    spark_warehouse_test = spark_text_frame(
        testing_requests, 'normalized_request_text', 'warehouse_intent'
    )
    warehouse_spark_result = measured_spark_run(
        spark_warehouse_train, spark_warehouse_test, '12 warehouse intents', 1.0
    )
    lr_primary = test_table.set_index('Model').loc['Logistic Regression / TF-IDF']
    spark_comparison = pd.DataFrame([
        {'Model': 'scikit-learn LR/TF-IDF', 'Accuracy': lr_primary.Accuracy,
         'Macro F1': lr_primary['Macro F1']},
        {'Model': 'Spark MLlib LR/HashingTF-IDF', 'Accuracy': warehouse_spark_result['Accuracy'],
         'Macro F1': warehouse_spark_result['Macro F1']}
    ])
    picture_table(spark_comparison.round(4), 'Same warehouse holdout: Spark versus scikit-learn')
    spark_comparison.to_csv(output_folder / 'spark_warehouse_comparison.csv', index=False)

    # Full source corpus: no primary warehouse test results used for tuning.
    retail_scale_data = retail_requests[['instruction', 'intent']].dropna().copy()
    retail_scale_data['normalized'] = retail_scale_data.instruction.map(normalize_request)
    retail_scale_data = retail_scale_data.reset_index(drop=True)
    all_retail_intents = set(retail_scale_data.intent)
    retail_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_seed)
    retail_split = None
    for train_idx, test_idx in retail_splitter.split(
        retail_scale_data, retail_scale_data.intent, retail_scale_data.normalized
    ):
        scale_train = retail_scale_data.iloc[train_idx].copy()
        scale_test = retail_scale_data.iloc[test_idx].copy()
        if set(scale_train.intent) == set(scale_test.intent) == all_retail_intents:
            retail_split = (scale_train, scale_test)
            break
    if retail_split is None:
        raise ValueError('Could not construct a full-retail grouped split with every intent present.')
    scale_train, scale_test = retail_split

    # One reproducible within-intent shuffle; nested subsets preserve class coverage.
    scale_train = scale_train.sample(frac=1, random_state=random_seed)
    scale_test_spark = spark_text_frame(scale_test, 'normalized', 'intent')
    scaling_results = []
    for fraction in [0.25, 0.50, 1.0]:
        training_subset = pd.concat([
            rows.head(max(1, int(np.ceil(len(rows) * fraction))))
            for _, rows in scale_train.groupby('intent', sort=False)
        ])
        scale_subset_spark = spark_text_frame(training_subset, 'normalized', 'intent')
        result = measured_spark_run(scale_subset_spark, scale_test_spark,
                                    'All retail intents', fraction)
        scaling_results.append(result)

    spark_scaling_table = pd.DataFrame(scaling_results)
    picture_table(spark_scaling_table.round(4), 'Spark local scaling results')
    spark_scaling_table.to_csv(output_folder / 'spark_scaling.csv', index=False)
    pd.DataFrame([warehouse_spark_result]).to_csv(
        output_folder / 'spark_warehouse_metrics.csv', index=False
    )

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(spark_scaling_table['Train rows'], spark_scaling_table['Fit seconds'], 'o-')
    axis.set(xlabel='Training requests', ylabel='Fit time (seconds)',
             title='Local Spark: training time by data size')
    plt.tight_layout()
    fig.savefig(output_folder / 'spark_scaling_curve.png', dpi=200)
    plt.show()
    plt.close(fig)
    discuss(f"Spark used {len(retail_scale_data):,} eligible source rows across "
            f"{len(all_retail_intents)} intents, with {len(scale_train):,} in the training "
            f"pool and {len(scale_test):,} in the fixed test set. The three "
            "fractions refer to the training pool, not to the total dataset. "
            "Fit times include the Spark pipeline; prediction times include collection. "
            "Single runs and local-mode overhead make the results exploratory, "
            "rather than evidence of distributed cluster speed-up.")
    spark_session.stop()

    # --- Notebook code cell 36 ---
    requests_per_day=10000; rework_minutes=5; hourly_euros=24; damage_delay_hours=2
    cost_rows=[]
    for name in [logistic_name,'CNN']:
        result=test_table.set_index('Model').loc[name]; daily_errors=requests_per_day*result.Errors/len(test_truth)
        damage_errors=np.sum((test_truth=='damaged_delivery')&(test_predictions[name]!=test_truth))
        cost_rows.append({'Model':name,'Est. misroutes/day':daily_errors,'Rework hours/day':daily_errors*rework_minutes/60,'Rework EUR/day':daily_errors*rework_minutes/60*hourly_euros,'Damage delay request-hours/day':requests_per_day*damage_errors/len(test_truth)*damage_delay_hours})
    cost_table=pd.DataFrame(cost_rows); picture_table(cost_table.round(2),'Illustrative business scenario')
    latency_ratio=cnn_result['CPU ms/request']/max(logistic_result['CPU ms/request'],1e-12)
    error_difference=(logistic_result.Errors-cnn_result.Errors)*requests_per_day/len(test_truth)
    learned = test_table[~test_table.Model.str.endswith('baseline')]
    score_span = learned['Macro F1'].max() - learned['Macro F1'].min()
    key_accuracy = test_table.set_index('Model').loc['Keyword baseline', 'Accuracy']
    robust = robustness_table.pivot(index='Model', columns='Perturbation', values='F1 drop')
    cnn_syn = robust.loc['CNN', 'Synonyms'] * 100
    cnn_typo = robust.loc['CNN', 'Typos'] * 100
    lr_syn = robust.loc[logistic_name, 'Synonyms'] * 100
    lr_typo = robust.loc[logistic_name, 'Typos'] * 100
    if 'hard_table' in globals() and not hard_table.empty:
        hard_f1 = hard_table.set_index('Model')['Macro F1']
        harder_evidence = (f"On the alternate split, fixed LR/BoW reaches {hard_f1['Logistic Regression / BoW (fixed)']:.4f}, "
                           f"CNN {hard_f1['CNN (fixed)']:.4f}, Transformer {hard_f1['Transformer (fixed)']:.4f}, "
                           f"and causal attention {hard_f1['Causal classifier (fixed)']:.4f}. "
                           "The fixed configurations and samples differ from the primary test, so this is not an isolated split-effect estimate.")
    else:
        harder_evidence = "No valid near-duplicate-separated test could be formed in this run."
    discuss(f"""### Results-led conclusion

    The primary learned models span macro F1 {learned['Macro F1'].min():.4f}–{learned['Macro F1'].max():.4f} (range {score_span*100:.2f} percentage points), with keyword accuracy {key_accuracy:.2%} and near-template overlap {residual_overlap:.2%}. This supports a qualified ceiling-effect interpretation: the template-rich clean test leaves little room for improvement among the strongest models, without establishing uniformly near-perfect scores or real-world generalisation. {harder_evidence} The perturbations further expose lexical dependence (Wang and Manning, 2012; Geirhos et al., 2020).

    CNN is the preferred candidate for a controlled pilot in the recorded experiment, with LR/BoW as a simpler classical challenger rather than treating LR/TF-IDF as the production winner. CNN records {int(cnn_result.Errors)} errors versus {int(logistic_result.Errors)} for {logistic_name} out of {len(test_truth):,}; its clean CPU latency is {latency_ratio:.2f} times that of LR. CNN loses {cnn_syn:.2f} and {cnn_typo:.2f} percentage points under synonyms and typos, versus {lr_syn:.2f} and {lr_typo:.2f} for the selected LR. The alternate split supports retaining LR/BoW as a challenger, but does not validate LR/TF-IDF or prove LR/BoW is robust to lexical edits. The paired test does not establish a clear correctness advantage over LR/TF-IDF after Holm adjustment, nor equivalence.

    The illustrative scenario estimates {error_difference:.1f} fewer misroutes per day for CNN compared with LR/TF-IDF; this is not measured savings. CNN's higher estimated damaged-delivery delay burden in the recorded run highlights the importance of per-intent costs. Prior to rollout, evaluate both pilot candidates with independently labelled warehouse requests, calibrate confidence thresholds, route low-confidence and out-of-scope tickets to humans, and consider a shared tracking queue. Monitor per-intent recall, latency and error costs.

    The synthetic data, correlated templates, imperfect perturbations, closed-set labels, nominal McNemar independence and unmeasured multi-node scalability limit generalisation. Five seeds measure optimisation variation, not transfer to actual warehouse operations. A true LLM comparison was not performed.""")

    cost_table.to_csv(output_folder / 'business_costs.csv', index=False)

    # --- Notebook code cell 37 ---
    classical_mask = test_table.Model.str.startswith(('Naive Bayes', 'Logistic Regression', 'Linear SVM'))
    neural_mask = test_table.Model.isin(['CNN', 'BiLSTM', 'Transformer', 'Causal classifier'])
    best_classical = test_table[classical_mask].sort_values('Macro F1', ascending=False).iloc[0]
    best_neural = test_table[neural_mask].sort_values('Macro F1', ascending=False).iloc[0]
    classical_gap = best_neural['Macro F1'] - best_classical['Macro F1']
    h1_supported = abs(classical_gap) <= 0.01

    # Compare the two model families across both lexical stress conditions.
    robustness_learned = robustness_table[robustness_table.Model.isin(
        test_table.loc[classical_mask | neural_mask, 'Model']
    )].copy()
    lexical_family = robustness_learned.assign(
        Family=np.where(robustness_learned.Model.isin(test_table.loc[neural_mask, 'Model']),
                        'Neural', 'Classical')
    ).groupby(['Family', 'Perturbation'])['F1 drop'].mean().unstack()
    picture_table(lexical_family.round(4), 'Mean F1 drop by family (descriptive)')
    lexical_supported = bool((lexical_family.loc['Neural'] < lexical_family.loc['Classical']).all())

    hard_evidence = 'Hard split unavailable'
    hard_supported = None
    if 'hard_table' in globals() and not hard_table.empty:
        hard_metrics = hard_table.set_index('Model')['Macro F1']
        strongest_hard_neural = hard_metrics.drop('Logistic Regression / BoW (fixed)').idxmax()
        hard_classical_f1 = hard_metrics.loc['Logistic Regression / BoW (fixed)']
        hard_neural_f1 = hard_metrics.loc[strongest_hard_neural]
        hard_supported = bool(hard_neural_f1 > hard_classical_f1)
        hard_evidence = (f"LR/BoW {hard_classical_f1:.4f}; "
                         f"{strongest_hard_neural} {hard_neural_f1:.4f}")

    h2_verdict = ('Inconclusive for hard split' if hard_supported is None
                  else 'Supported' if lexical_supported and hard_supported
                  else 'Partly supported' if lexical_supported or hard_supported
                  else 'Not supported')

    hypothesis_results = pd.DataFrame([
        {'Hypothesis': 'H1: Comparable primary F1',
         'Evidence': f"{best_classical.Model}: {best_classical['Macro F1']:.4f}; "
                     f"{best_neural.Model}: {best_neural['Macro F1']:.4f}; gap {abs(classical_gap)*100:.2f} pp",
         'Verdict': 'Supported descriptively' if h1_supported else 'Not supported by criterion'},
        {'Hypothesis': 'H2: Neural robustness',
         'Evidence': f"Neural mean lexical declines lower in both tests: {lexical_supported}. {hard_evidence}",
         'Verdict': h2_verdict}
    ])
    picture_table(hypothesis_results, 'Hypotheses and experimental verdicts')
    hypothesis_results.to_csv(output_folder / 'hypothesis_verdicts.csv', index=False)

    calibration_best = calibration_table.sort_values('ECE').iloc[0]
    quickest = resource_table.sort_values('CPU ms/request').iloc[0]
    accuracy_winner = test_table.sort_values('Accuracy', ascending=False).iloc[0]
    f1_winner = test_table.sort_values('Macro F1', ascending=False).iloc[0]
    question_results = pd.DataFrame([
        ['Accuracy', f"{accuracy_winner.Model}: {accuracy_winner.Accuracy:.2%}", 'Clean-test performance'],
        ['Macro F1', f"{f1_winner.Model}: {f1_winner['Macro F1']:.4f}", 'Strongest macro average'],
        ['Uncertainty', f"{calibration_best.Model}: ECE {calibration_best.ECE:.4f}; "
                        f"CNN vs LR Holm p={comparison['p Holm']:.4g}", 'Calibration and paired uncertainty; no equivalence claim'],
        ['Robustness', hard_evidence, 'See lexical and grouped results; H2 ' + h2_verdict.lower()],
        ['Cost', f"Fastest learned model: {quickest.Model}, {quickest['CPU ms/request']:.4f} ms/request",
                 'Use training time, model size and per-intent costs alongside latency']
    ], columns=['Research question', 'Evidence', 'Verdict'])
    picture_table(question_results, 'Research question: evidence and verdict')
    question_results.to_csv(output_folder / 'research_question_verdicts.csv', index=False)

    print(f"Experiment complete. Results saved to {output_folder}")
