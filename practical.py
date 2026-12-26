"""Fine-tune the final FLAN-T5 encoder block on illustrative delivery tickets.
Install torch transformers==4.57.3 sentencepiece scikit-learn.
Set FLAN_DIR to a local google/flan-t5-small snapshot for offline execution.
"""
import os
import torch
from transformers import AutoTokenizer, T5EncoderModel
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(2)
torch.manual_seed(42)
source = os.getenv('FLAN_DIR','google/flan-t5-small')
tokenizer = AutoTokenizer.from_pretrained(source)
encoder = T5EncoderModel.from_pretrained(source)
encoder.requires_grad_(False)
encoder.encoder.block[-1].requires_grad_(True)
head = torch.nn.Linear(encoder.config.d_model,2)
train = ['glass is cracked','broken glass bottle','damaged rim','glass has a chip',
         'late delivery','shipment delayed','parcel is overdue','order has not arrived']
test = ['cracked glass bottle','damaged glass','delivery is overdue','late shipment']
labels = torch.tensor([0]*4+[1]*4)
truth = torch.tensor([0,0,1,1])
baseline = make_pipeline(TfidfVectorizer(),LogisticRegression()).fit(train,labels.numpy())
print('TF-IDF predictions',baseline.predict(test))

def predict(texts):
    tokens = tokenizer(texts,padding=True,return_tensors='pt')
    features = encoder(**tokens).last_hidden_state
    mask = tokens.attention_mask.unsqueeze(-1)
    return head((features*mask).sum(1)/mask.sum(1))

opt = torch.optim.AdamW([{'params': encoder.encoder.block[-1].parameters(),'lr':.0001},
                         {'params':head.parameters(),'lr':.01}])
encoder.train()
for step in range(10):
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(predict(train),labels)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
encoder.eval()
with torch.no_grad():
    pred = predict(test).argmax(1)
print('Transformer predictions',pred.tolist(),'correct out of four',int((pred==truth).sum()))
