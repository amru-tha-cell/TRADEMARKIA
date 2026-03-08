from sklearn.datasets import fetch_20newsgroups

def load_data():

    dataset = fetch_20newsgroups(
        subset='all',
        remove=('headers', 'footers', 'quotes')
    )

    documents = dataset.data
    labels = dataset.target
    categories = dataset.target_names

    return documents, labels, categories