"""лемматизация, варианты написания брендов и характеристики товаров"""

import re
from collections import Counter

import numpy as np
import pymorphy3

WORDS = re.compile(r"[а-я]+|[a-z]+|[0-9]+")
IGNORE = set(
    "в из по к на для от со под с и или у до без во за а при купить продажа продам продаю недорого авито скрыто".split()
)
ALIAS = {}
for row in """iphone айфон айфоны ифон
apple эпл эппл
samsung самсунг
galaxy гэлакси галакси
xiaomi ксяоми сяоми ксиаоми
redmi редми
huawei хуавей хуавэй
honor хонор
sony сони
playstation ps плейстейшен плейстейшн
pro про
plus плюс
max макс
lite лайт
macbook макбук
ipad айпад
airpods аирподс эирподс
gb гб гигабайт
tb тб терабайт
см cm
мм mm
шт штука штук штуки
комплект компл набор
оригинал оригинальный ориг original
бу бэушный
новый new
nike найк найки
adidas адидас
reebok рибок
balance баланс
asics асикс
puma пума
gucci гуччи
jordan джордан
zara зара
lego лего
bosch бош
lada ваз лада
toyota тойота тоета
hyundai хендай хундай хенде
bmw бмв
nissan ниссан
kia киа кия
ford форд
volkswagen фольксваген
renault рено
audi ауди
mercedes мерседес
авто автомобиль машина
мужской муж мужская мужские
женский жен женская женские
детский дет детская детские
размер разм размером
черный black
белый white
красный red
синий blue
зеленый green
серый grey gray
розовый pink
бежевый beige
""".splitlines():
    vals = row.split()
    for val in vals:
        ALIAS[val] = vals[0]


def tokens(s):
    return WORDS.findall(
        s.lower()
        .replace("ё", "е")
        .replace("б/у", "бу")
        .replace("б.у.", "бу")
        .replace("р-р", "размер")
    )


def build():
    k = np.load("keep.npy")
    a = np.load("arr.npz")
    q, t = a["query"][k], a["title"][k]
    used_q = set(map(int, np.unique(q)))
    used_t = set(map(int, np.unique(t)))
    c = Counter()

    def read():
        with open("words.txt", encoding="utf-8") as file:
            for used in [used_q, used_t]:
                for i in range(int(file.readline())):
                    line = file.readline()
                    if i in used:
                        yield tokens(line)
                    else:
                        yield ()

    for w in read():
        c.update(w)
    morph = pymorphy3.MorphAnalyzer()
    norm = {}
    for word, count in c.items():
        lemma = word
        if word in IGNORE:
            continue
        if word in ALIAS:
            lemma = ALIAS[word]
        elif "а" <= word[0] <= "я" and len(word) > 2 and count >= 3:
            lemma = morph.normal_forms(word)[0].replace("ё", "е")
        lemma = ALIAS.get(lemma, lemma)
        if lemma not in IGNORE:
            norm[word] = lemma
    lex = {w: i + 1 for i, w in enumerate(sorted(set(norm.values())))}
    print("vocab", len(c), len(lex), flush=True)
    words = {w: lex[v] for w, v in norm.items()}
    codes = np.zeros(len(lex) + 1, "i4")
    for j, row in enumerate(
        [
            "новый бирка этикетка",
            "бу подержанный пробег",
            "оригинал фирменный",
            "копия реплика аналог",
            "неисправный ремонт запчасть разбор дефект разбитый восстановление нерабочий сломанный",
            "доставка заказ опт наличие магазин акция склад рассрочка",
            "комплект пара шт лот упаковка",
            "мужской мальчик мужчина",
            "женский девочка женщина",
            "детский ребенок малыш",
            "черный белый красный синий зеленый серый розовый бежевый желтый коричневый фиолетовый серебристый голубой",
            "gb tb см мм кг л м вт квт гц дюйм размер xl xs xxs xxl xxs",
            "передний задний левый правый",
            "pro plus max ultra lite mini air super ti se",
            "чехол запчасть стекло коробка аксессуар запчасти крышка кабель",
            "бесплатно дар обмен договорной торг срочно",
        ]
    ):
        for w in row.split():
            if w in lex:
                codes[lex[w]] |= 1 << j
    for w, i in lex.items():
        if w.isdigit():
            codes[i] |= 1 << 16
        if w.isascii() and w.isalpha():
            codes[i] |= 1 << 17
    from array import array

    ids = array("i")
    ptr = array("i", [0])
    for ws in read():
        ids.extend(dict.fromkeys(words[w] for w in ws if w in words))
        ptr.append(len(ids))
    with open("words.txt", encoding="utf-8") as f:
        nq = int(f.readline())
    np.savez(
        "canon9.npz",
        q=q,
        t=t + nq,
        codes=codes,
        ptr=np.asarray(ptr),
        ids=np.asarray(ids),
    )
    print("ids", len(ids), len(ptr), flush=True)


if __name__ == "__main__":
    build()
