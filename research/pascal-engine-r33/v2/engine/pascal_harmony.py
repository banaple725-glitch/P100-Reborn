"""OpenAI Harmony messages and a standalone byte BPE using the published vocabulary."""
from datetime import datetime
import json
from pascal_bpe import Vocabulary

class Harmony(Vocabulary):
    def __init__(self,root,n):
        self.root=root
        tok=json.loads((root/'tokenizer.json').read_bytes())
        split,byte=tok['pre_tokenizer']['pretokenizers']
        model=tok['model']
        if (model['type']!='BPE' or not model['ignore_merges'] or tok['normalizer'] is not None
            or byte['type']!='ByteLevel' or byte['add_prefix_space'] or byte['use_regex']
            or split['behavior']!='Isolated' or split['invert']):raise ValueError('unsupported tokenization')
        self.pattern=split['pattern']['Regex']
        self.ids=model['vocab']
        self.specials={x['content']:x['id'] for x in tok['added_tokens'] if x['special']}
        self.ids.update(self.specials)
        self.tokens={v:k for k,v in self.ids.items()}
        self.profile='o200k_harmony'
        self.begin=self.end=self.pairs=None
        self.n=n
        self.merges=model['merges']
        gen=json.loads((root/'generation_config.json').read_bytes())
        stop=gen['eos_token_id']
        self.stops=sorted(set(stop if isinstance(stop,list) else [stop]))
        if (len(self.ids)!=len(self.tokens) or not all(c in self.ids for c in self.symbols)
            or max(self.tokens)>=n or not all(x in self.tokens for x in self.stops)
            or not {self.ids['<|return|>'],self.ids['<|call|>']}.issubset(self.stops)):
            raise ValueError('invalid Harmony vocabulary or stop set')
    def setup(self):
        import regex
        self.words=regex.compile(self.pattern)
        self.special=regex.compile('|'.join(map(regex.escape,sorted(self.specials,key=len,reverse=True))))
        self.user=None
        self.pairs={tuple(v):i for i,v in enumerate(self.merges)}
        self.merges=None
    def render(self,messages,reasoning='medium',date=None,tools=None):
        # Use the official model template in a sandbox. Never load remote Python code.
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        def fail(message):raise ValueError(message)
        env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
        env.globals.update(raise_exception=fail,strftime_now=lambda pattern:date or datetime.now().strftime(pattern))
        env.filters['tojson']=lambda x,**kw:json.dumps(x,ensure_ascii=False,**kw)
        tmpl=env.from_string((self.root/'chat_template.jinja').read_text(encoding='utf8'))
        return tmpl.render(messages=messages,reasoning_effort=reasoning,tools=tools,
                           add_generation_prompt=True).encode('utf8')
    def decode(self,ids):
        out=bytearray()
        for i in ids:
            word=self.tokens.get(i)
            if word is None:raise ValueError('unassigned tokenizer ID '+str(i))
            if word in self.specials:out.extend(word.encode('utf8'))
            else:out.extend(self.raw[b] for b in word)
        return bytes(out)
    def answer(self,ids):
        # Do not treat a private analysis message as a user-facing completion.
        raw=self.decode(ids)
        marker=b'<|channel|>final<|message|>'
        if marker in raw:
            final=raw.rsplit(marker,1)[1]
            return final.split(b'<|return|>')[0].split(b'<|endoftext|>')[0].split(b'<|end|>')[0]
        if raw.endswith(b'<|call|>'):return raw.split(b'<|start|>assistant')[-1]
        return b''

