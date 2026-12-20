"""сравнение явно указанных характеристик запроса и объявления"""

from functools import lru_cache
import re
import unicodedata
import math

CAT = {27: 'adult', 29: 'child', 10: 'car', 97: 'game', 101: 'computer', 84: 'phone', 32: 'av'}
SLOTS = (
    'role',
    'adult_size',
    'child_size',
    'alpha_size',
    'shoe_size',
    'phone_model',
    'console_model',
    'watch_model',
    'gpu_model',
    'variant',
    'ram_type',
    'capacity_gb',
    'ram_gb',
    'tire_diameter',
    'tire_width',
    'tire_aspect',
    'bolt_pattern',
    'wheel_offset',
    'side',
    'axle',
    'vehicle',
    'inch',
    'length_mm',
    'power_w',
    'quantity',
    'condition',
)


def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).casefold().replace('ё', 'е')
    return re.sub(r'[–—−]', '-', s).replace('×', 'x')


def patterns(s, pat):
    return re.findall(pat, s, re.I)


def sizes(s, ranges):
    ans = set()
    for a, b in ranges:
        a = int(a)
        b = int(b) if b else a
        if b < a:
            a, b = b, a
        if b-a <= 20:
            ans.update(range(a, b+1))
        else:
            ans.update([a, b])
    return ans

SHOE = re.compile(r'\b(?:ботин\w*|сапог\w*|кроссов\w*|туфл\w*|кед\w*|кеды|обув\w*|сандал\w*|босонож\w*|лофер\w*|мокасин\w*|сланц\w*|угг\w*|вален\w*|чешк\w*)\b')
CLOTH = re.compile(r'\b(?:куртк\w*|пуховик\w*|дубленк\w*|пальто|плащ\w*|плать\w*|брюк\w*|джинс\w*|юбк\w*|рубаш\w*|футбол\w*|пиджак\w*|свитер\w*|кофт\w*|худи|свитшот\w*|жилет\w*|шуб\w*|костюм\w*|комбинезон\w*|слип\w*|боди|толстов\w*|леггинс\w*|лосин\w*)\b')
BAG = re.compile(r'\b(?:сумк\w*|рюкзак\w*|кошел\w*|портфел\w*|клатч\w*)\b')
# тип товара определяем по ключевым словам
ROLE_RX = {
    'phone': {
        'accessory': r'\b(?:чехол\w*|чехл\w*|накладк\w*|защитн\w*\s+(?:стекл\w*|пленк\w*)|ремеш\w*|зарядн\w*\s+устройств\w*|зарядк\w*|кабел\w*|адаптер\w*|держател\w*|бампер\w*)\b',
        'part': r'\b(?:диспле\w*|экран\w*|аккумулятор\w*|батаре\w*|шлейф\w*|матриц\w*|задн\w*\s+крышк\w*|корпус\w*|запчаст\w*)\b',
        'phone': r'\b(?:iphone|айфон\w*|ифон\w*|смартфон\w*|телефон\w*|samsung|самсунг\w*|galaxy|redmi|редми|xiaomi|сяоми|ксиаоми|oneplus|realme|honor|huawei)\b',
        'watch': r'\b(?:apple\s*watch|эпл\s*вотч|смарт[- ]?час\w*|amazfit|galaxy\s*watch)\b',
        'tablet': r'\b(?:ipad|айпад\w*|планшет\w*)\b',
        'headphone': r'\b(?:airpods|аирподс\w*|эйрподс\w*|наушник\w*)\b',
    },
    'game': {
        'game': r'\b(?:игр[ауые]|игры|диск\w*|картридж\w*|gta|гта|fifa|mortal\s*kombat|call\s*of\s*duty|майнкрафт|minecraft|spider[- ]?man|cyberpunk|киберпанк|uncharted|tekken|witcher|ведьмак)\b',
        'controller': r'\b(?:геймпад\w*|джойстик\w*|контроллер\w*|dualshock\w*|dualsense\w*|руль\w*)\b',
        'accessory': r'\b(?:чехол\w*|кабел\w*|шнур\w*|подставк\w*|креплен\w*|зарядк\w*|адаптер\w*|блок\s+питан\w*)\b',
        'service': r'\b(?:аренд\w*|прокат\w*|ремонт\w*|прошивк\w*|услуг\w*|аккаунт\w*|подписк\w*|пополнен\w*)\b',
        'console': r'\b(?:приставк\w*|консол\w*|playstation\s*[1-5]?|плейстейш\w*\s*[1-5]?|ps\s*[1-5]|пс\s*[1-5]|xbox|иксбокс|nintendo\s*switch|свитч)\b',
    },
    'computer': {
        'laptop': r'\b(?:ноутбук\w*|macbook|макбук\w*)\b',
        'pc': r'\b(?:системн\w*\s+блок\w*|игров\w*\s+(?:пк|компьютер\w*)|компьютер\w*|пк)\b',
        'gpu': r'\b(?:видео\s*карт\w*|rtx\s*\d{3,4}|gtx\s*\d{3,4}|rx\s*\d{3,4}|geforce|radeon)\b',
        'ram': r'\b(?:оперативн\w*\s+памят\w*|озу|(?:lp)?ddr\s*[2-5]|sodimm|dimm)\b',
        'storage': r'\b(?:ssd|ссд|hdd|жестк\w*\s+диск\w*|накопител\w*|m[ .]?2|nvme|ссд)\b',
        'motherboard': r'\b(?:материнск\w*\s+плат\w*|матплат\w*)\b',
        'cpu': r'\b(?:процессор\w*|ryzen|core\s*i[3579])\b',
        'psu': r'\b(?:блок\s+питан\w*|бп)\b',
        'case': r'\b(?:корпус\w*)\b',
        'monitor': r'\b(?:монитор\w*)\b',
        'peripheral': r'\b(?:клавиатур\w*|мыш[ьи]\w*|наушник\w*|роутер\w*)\b',
    },
    'car': {
        'tire': r'\b(?:шин[ауы]|шины|резин\w*|покрыш\w*)\b',
        'wheel': r'\b(?:диск\w*|колес\w*|лить[её]|штампов\w*)\b',
        'lamp': r'\b(?:фар\w*|фонар\w*)\b',
        'bumper': r'\b(?:бампер\w*)\b',
        'engine': r'\b(?:двигател\w*|мотор\w*|двс)\b',
        'gearbox': r'\b(?:кпп|акпп|мкпп|коробк\w*\s+передач)\b',
        'body': r'\b(?:крыл[оья]\w*|двер[ьи]\w*|капот\w*|порог\w*)\b',
        'brake': r'\b(?:суппорт\w*|тормозн\w*\s+(?:диск\w*|колодк\w*))\b',
        'suspension': r'\b(?:амортизатор\w*|стойк\w*|рычаг\w*)\b',
    },
    'av': {
        'tv': r'\b(?:телевизор\w*|tv)\b',
        'audio': r'\b(?:усилител\w*|проигрывател\w*|колонк\w*|акустик\w*|саундбар\w*)\b',
        'projector': r'\b(?:проектор\w*)\b',
        'accessory': r'\b(?:кабел\w*|адаптер\w*|кронштейн\w*|пульт\w*|пантограф\w*)\b',
    },
}
ROLE_RX = {k: {x: re.compile(y) for x, y in a.items()} for k, a in ROLE_RX.items()}
BASE = {
    'phone': {'phone', 'watch', 'tablet', 'headphone'},
    'game': {'console'},
    'computer': {
        'pc', 'laptop', 'gpu', 'ram', 'storage', 'cpu',
        'motherboard', 'psu', 'case', 'monitor',
    },
    'av': {'tv', 'audio', 'projector'},
    'car': set(),
}
SECONDARY = {'accessory', 'part', 'controller', 'game', 'service', 'peripheral'}
# комплект с чехлом не означает запрос на чехол
BUNDLE = re.compile(r'\b(?:с|со|в комплекте|плюс|бонусом|в подарок)\s+(?:\w+\s+)?$')


def role(s, cat, is_query):
    if cat in ('adult', 'child'):
        matches = []
        for k, r in [('shoe', SHOE), ('clothes', CLOTH), ('bag', BAG)]:
            m = r.search(s)
            if m:
                matches.append((m.start(), k))
        return {min(matches)[1]} if matches else set()
    a = ROLE_RX.get(cat, {})
    matches = []
    for k, r in a.items():
        m = r.search(s)
        if m and not (k in SECONDARY and BUNDLE.search(s[max(0, m.start()-32):m.start()])):
            matches.append((m.start(), k))
    if not matches:
        return set()
    first = sorted(matches)
    # в запросе "iphone 15 чехол" важен именно аксессуар
    if is_query and cat in ('phone', 'game', 'av'):
        v = [x for x in first if x[1] in SECONDARY]
        if v:
            return {v[0][1]}
    # для заголовка важен порядок товара и аксессуара
    return {first[0][1]}


def nval(x):
    return float(x.replace(',', '.'))


def value_set(s, pat, convert):
    ans = set()
    for a, b in re.findall(pat, s):
        try:
            ans.add(convert(nval(a), b))
        except (ValueError, OverflowError):
            pass
    return ans


def parse(text, category, is_query=False):
    s = norm(text)
    cat = CAT.get(int(category), 'other')
    r = role(s, cat, is_query)
    out = {}

    def add(k, v):
        v = set(v)
        if v:
            out.setdefault(k, set()).update(v)

    add('role', r)
    if cat in ('adult', 'child'):
        # числовые размеры учитываем в соответствующих категориях
        alpha = r'(?<![a-zа-я0-9])(?:xxxs|xxs|xs|s|m|l|xl|xxl|xxxl|xxxxl|[2-5]xl)(?![a-zа-я0-9])'
        aa = patterns(s, alpha)
        add('alpha_size', [{'2xl': 'xxl', '3xl': 'xxxl', '4xl': 'xxxxl', '5xl': 'xxxxxl'}.get(t, t) for t in aa])
        explicit = patterns(s, r'(?:размер\w*|рост|р-р|\bр\.?)(?:\s*[:=]\s*|\s*)(\d{2,3})(?:\s*[-/]\s*(\d{2,3}))?(?!\d)')
        explicit += patterns(s, r'(?<!\d)(\d{2,3})(?:\s*[-/]\s*(\d{2,3}))?\s*(?:р-р|размер\w*|р\.?)(?![а-яa-z0-9])')
        # отсекаем цены, единицы измерения и числа внутри слов
        bare = patterns(s, r'(?<![\w/.,])(\d{2,3})(?:\s*[-/]\s*(\d{2,3}))?(?![\w.,]|\s*(?:руб|₽|см|мм|кг|лет|год|шт|р\.ц))')
        vv = sizes(s, explicit+bare)
        if cat == 'child':
            add('child_size', [i for i in vv if 50 <= i <= 176 and (i >= 74 or i in (50, 52, 54, 56, 60, 62, 64, 68, 70, 72))])
            if 'shoe' in r:
                add('shoe_size', [i for i in vv if 16 <= i <= 45])
        elif 'shoe' in r:
            add('shoe_size', [i for i in vv if 30 <= i <= 50])
        elif 'clothes' in r:
            add('adult_size', [i for i in vv if 34 <= i <= 76])
        elif explicit or is_query:
            # без типа одежды сравниваем только совпадающие поля
            add('adult_size', [i for i in vv if 34 <= i <= 76])
            add('shoe_size', [i for i in vv if 30 <= i <= 50])
    if cat in ('phone', 'computer', 'game', 'av'):
        if cat == 'phone':
            for a, b in patterns(s, r'(?:\biphone|\bайфон\w*|\bифон\w*)\s*(se|x[rs]?|\d{1,2})\s*(pro\s*max|про\s*макс|pro|про|plus|плюс|mini|мини|max|макс)?(?!\d)'):
                add('phone_model', ['iphone:'+a])
                add('variant', [re.sub(
                    r'\s+',
                    '',
                    b.replace('про', 'pro').replace('макс', 'max').replace('плюс', 'plus').replace('мини', 'mini'),
                )] if b else [])
            for a in patterns(s, r'\b(?:galaxy|samsung|самсунг|галакси)\s*([aszm]\s*\d{1,2})(?!\d)'):
                add('phone_model', ['samsung:'+a.replace(' ', '')])
            for a, b in patterns(s, r'\b(?:redmi|редми)\s*(note|нот)?\s*(\d{1,2})(?!\d)'):
                add('phone_model', ['redmi:'+('note' if a else '')+b])
            for a, b in patterns(s, r'\b(?:apple\s*watch|эпл\s*вотч)\s*(ultra|ультра|series|серия|se)?\s*(\d{1,2})?(?!\d)'):
                if a or b:
                    add('watch_model', [('ultra' if a in ('ultra', 'ультра') else 'se' if a == 'se' else 'series')+':'+(b or '?')])
        if cat == 'game':
            for a, b in patterns(s, r'\b(?:ps|пс|playstation|плейстейш\w*)\s*([1-5])\s*(slim|слим|pro|про|fat|фат)?(?!\d)'):
                add('console_model', ['ps'+a])
                add('variant', [{'слим': 'slim', 'про': 'pro', 'фат': 'fat'}.get(b, b)] if b else [])
            for a, b in patterns(s, r'\b(?:xbox|иксбокс|икс\s*бокс)\s*(series|серия|one|ван|360)\s*([sxсх])?(?![a-zа-я0-9])'):
                gen = {'серия': 'series', 'ван': 'one'}.get(a, a)
                v = {'с': 's', 'х': 'x'}.get(b, b)
                add('console_model', ['xbox:'+gen])
                add('variant', [v] if v else [])
            if re.search(r'\b(?:nintendo\s*switch|нинтендо\s*свитч)\b', s):
                add('console_model', ['switch'])
                add('variant', patterns(s, r'\b(?:lite|oled|лайт)\b'))
        if cat == 'computer':
            for a, b, c in patterns(s, r'\b(rtx|gtx|rx|ртх|гтх)\s*(\d{3,4})\s*(ti\s*super|ti|super|xtx|xt)?(?!\d)'):
                add('gpu_model', [{'ртх': 'rtx', 'гтх': 'gtx'}.get(a, a)+b])
                add('variant', [re.sub(r'\s+', '', c)] if c else [])
            add('ram_type', [v.replace(' ', '') for v in patterns(s, r'\b((?:lp)?ddr\s*[2-5])\b')])
        # 1 ТБ и 1024 ГБ приводим к 1000 ГБ
        cap = value_set(
            s,
            r'(?<!\d)(\d{1,5}(?:[.,]\d+)?)\s*(tb|тб|gb|гб|гигабайт\w*|терабайт\w*)(?![a-zа-я])',
            lambda x, u: round(x*1000 if u in ('tb', 'тб') or u.startswith('терабайт') else (1000 if x == 1024 else x)),
        )
        if 'ram' in r:
            add('ram_gb', cap)
            for a, b in patterns(s, r'\b([2-8])\s*[xх*]\s*(4|8|16|32|64)\s*(?:gb|гб)?\b'):
                add('ram_gb', [int(a)*int(b)])
        elif cat == 'phone':
            for a, b in patterns(s, r'\b(2|3|4|6|8|12|16|18|24|32)\s*[/+]\s*(64|128|256|512|1024|2048)\b'):
                add('ram_gb', [int(a)])
                add('capacity_gb', [1000 if b == '1024' else int(b)])
            add('capacity_gb', [x for x in cap if x >= 32])
        else:
            add('capacity_gb', cap)
        add('power_w', value_set(
            s,
            r'(?<!\d)(\d{1,4}(?:[.,]\d+)?)\s*(квт|kw|вт|w)(?![a-zа-я])',
            lambda x, u: round(x*(1000 if u in ('квт', 'kw') else 1)),
        ))
        add('inch', value_set(
            s,
            r'(?<!\d)(\d{1,2}(?:[.,]\d+)?)\s*(дюйм\w*|inch\w*|["″])',
            lambda x, u: round(x, 2),
        ))
    if cat == 'car':
        for a, b, c in patterns(s, r'(?<!\d)(\d{3})\s*[/\\]\s*(\d{2})\s*[rр]\s*(\d{2})(?!\d)'):
            if 105 <= int(a) <= 395 and 20 <= int(b) <= 95 and 10 <= int(c) <= 23:
                add('tire_width', [int(a)])
                add('tire_aspect', [int(b)])
                add('tire_diameter', [int(c)])
        if 'tire' in r or 'wheel' in r:
            add('tire_diameter', [int(v) for v in patterns(s, r'(?<![а-яa-z])(?:r|р)\s*([1-2][0-9])(?!\d)') if 10 <= int(v) <= 24])
            for a, b in patterns(s, r'(?<!\d)([3-8])\s*[xх*]\s*(\d{2,3}(?:[.,]\d+)?)(?!\d)'):
                if 90 <= nval(b) <= 180:
                    add('bolt_pattern', [(int(a), round(nval(b), 1))])
            add('wheel_offset', [int(v) for v in patterns(s, r'\b(?:et|ет)\s*(-?\d{1,2})\b')])
        add('side', ['left'] if re.search(r'\b(?:лев(?:ый|ая|ое|ые|ого|ой|ую|ых|ым|ому|ом)|лев\.|lh)\b', s) else [])
        add('side', ['right'] if re.search(r'\b(?:прав(?:ый|ая|ое|ые|ого|ой|ую|ых|ым|ому|ом)|прав\.|rh)\b', s) else [])
        add('axle', ['front'] if re.search(r'\bпередн\w*\b', s) else [])
        add('axle', ['rear'] if re.search(r'\bзадн\w*\b', s) else [])
        for a, b in patterns(s, r'\b(ваз|lada|лада|гaз|газ|уаз)\s*[- ]?([1-9]\d{3,4})(?!\d)'):
            add('vehicle', [('lada' if a in ('ваз', 'лада', 'lada') else a)+':'+b])
        for a, b in patterns(s, r'\b(audi|ауди|bmw|бмв|mercedes|мерседес)\s*([abefgxw]\s*\d{1,3})(?!\d)'):
            brand = {'ауди': 'audi', 'бмв': 'bmw', 'мерседес': 'mercedes'}.get(a, a)
            add('vehicle', [brand+':'+b.replace(' ', '')])
    # длины в мм, возможно несколько размеров
    if cat not in ('adult', 'child', 'car'):
        add('length_mm', value_set(
            s,
            r'(?<!\d)(\d{1,4}(?:[.,]\d+)?)\s*(мм|mm|см|cm|метр\w*|m|м)(?![a-zа-я])',
            lambda x, u: round(x*(1 if u in ('мм', 'mm') else 10 if u in ('см', 'cm') else 1000)),
        ))
    add('quantity', [int(x) for x in patterns(s, r'(?<!\d)(\d{1,3})\s*(?:шт\.?|штук\w*|ед\.?)(?![а-яa-z])')])
    if re.search(r'\b(?:нов(?:ый|ая|ое|ые|ого|ой|ых|ым|ую)|неиспользован\w*|с бирк\w*)\b', s):
        add('condition', ['new'])
    if re.search(r'\b(?:б\s*/\s*у|бу|подержан\w*|бывш\w*\s+в\s+употреблен\w*)\b', s):
        add('condition', ['used'])
    if not out.get('role'):
        for k, rname in [
            ('phone_model', 'phone'),
            ('watch_model', 'watch'),
            ('console_model', 'console'),
            ('gpu_model', 'gpu'),
            ('ram_type', 'ram'),
        ]:
            if k in out:
                add('role', [rname])
                break
    return out


def compare(q, t):
    # пропущенная характеристика не считается несовпадением
    ret = []
    for k in SLOTS:
        a = q.get(k, set())
        b = t.get(k, set())
        if not a:
            ret.append(0)
        elif not b:
            ret.append(3)
        elif a & b:
            ret.append(1)
        elif k == 'role' and (('wheel' in a and 'tire' in b) or ('tire' in a and 'wheel' in b)):
            # комплект колёс может содержать шины и диски
            ret.append(2)
        else:
            ret.append(2)
    return ret
