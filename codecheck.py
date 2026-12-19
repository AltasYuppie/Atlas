"""Limited expression reader. No execution of submitted code."""
import ast,operator,re,math
def need(test):
    if not test:raise ValueError()
def integer(x):
    need(type(x) is int and abs(x)<2**31)
    return x
def calc(n):
    if isinstance(n,ast.Constant):
        if type(n.value) is str:
            need(n.value.isprintable())
            return n.value
        return integer(n.value)
    if isinstance(n,(ast.List,ast.Tuple)):
        a=[calc(x) for x in n.elts]
        return a if isinstance(n,ast.List) else tuple(a)
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)):
        v=integer(calc(n.operand))
        return -v if isinstance(n.op,ast.USub) else v
    if isinstance(n,ast.BinOp):
        a,b=integer(calc(n.left)),integer(calc(n.right))
        if isinstance(n.op,ast.Pow):need(0<=b<=32)
        return integer({ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Pow:operator.pow}[type(n.op)](a,b))
    if isinstance(n,ast.Subscript):
        val=calc(n.value)
        s=n.slice
        k=slice(*(integer(calc(x)) if x else None for x in (s.lower,s.upper,s.step))) if isinstance(s,ast.Slice) else integer(calc(s))
        return val[k]
    if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and not n.keywords:
        args=[calc(a) for a in n.args]
        f=n.func.id
        if f=='range':
            r=range(*(integer(v) for v in args))
            need(len(r)<=10000)
            return r
        need(len(args)==1)
        if f=='sum':return integer(sum(integer(i) for i in args[0]))
        if f=='abs':return abs(integer(args[0]))
        return {'len':len,'min':min,'max':max}[f](args[0])
    raise ValueError()
num=r'(-?(?:0|[1-9]\d{0,8}))'
def cs(e,unity):
    m=re.fullmatch(num+r'\s*([+*/%\-])\s*'+num,e)
    if m:
        a,b=int(m[1]),int(m[3])
        op=m[2]
        need(not (op=='-' and '--' in e))
        if op in '/%':
            d=abs(a)//abs(b)*(-1 if (a<0)!=(b<0) else 1)
            return d if op=='/' else a-b*d
        return integer({'+':operator.add,'-':operator.sub,'*':operator.mul}[op](a,b))
    m=re.fullmatch(r'(Math|Mathf)\.(Abs|Min|Max|Clamp)\(([^()]*)\)',e)
    if m:
        need((m[1]=='Mathf')==unity)
        vals=[x.strip() for x in m[3].split(',')]
        need(all(re.fullmatch(num,x) for x in vals))
        a=list(map(int,vals))
        need(len(a)==dict(Abs=1,Min=2,Max=2,Clamp=3)[m[2]])
        if m[2]=='Clamp':
            need(a[1]<=a[2])
            return max(a[1],min(a[0],a[2]))
        return dict(Abs=abs,Min=min,Max=max)[m[2]](*a)
    m=re.fullmatch(r'new Vector([23])Int\(([^()]*)\)\.(x|y|z|sqrMagnitude)',e)
    if m and unity:
        vals=[x.strip() for x in m[2].split(',')]
        need(len(vals)==int(m[1]) and all(re.fullmatch(num,x) for x in vals))
        a=list(map(int,vals))
        return integer(sum(x*x for x in a)) if m[3]=='sqrMagnitude' else a['xyz'.index(m[3])]
    raise ValueError()
def solve(q):
    if len(q)>650 or '\n' in q:return
    q=re.split(r'(?i)\?\s*Antworte nur mit dem gesuchten Wort oder Zahlenwert, bei fehlender Information nur „unbekannt“\.\s*$',q)[0].strip()
    m=re.fullmatch(r'(?i)(?:atlas[ ,]+)?(?:in )?(python(?: 3)?|c#(?: ganzzahldivision)?|unity(?: c#)?)\s*[.:,]?\s+(?:(was ergibt|welchen wert hat|was liefert|was ist|ergebnis von|wie viele werte liefert|was gibt)\s+)?(.+?)\s*\??',q)
    if not m:return
    lang,phrase,expr=m.groups()
    e=expr.strip().strip('\x60')
    if not e or len(e)>280:return
    try:
        count=(phrase or '').casefold().startswith('wie viele')
        if lang.lower().startswith('python'):
            if '#' in e or '\\' in e or '\x00' in e:return
            node=ast.parse(e,mode='eval').body
            need(sum(1 for _ in ast.walk(node))<70)
            result=calc(node)
            if count:result=len(result)
        else:
            if count:return
            result=cs(e,lang.lower().startswith('unity'))
        if isinstance(result,str) and (not result.strip() or result!=result.strip()):return repr(result)
        return str(result)
    except (SyntaxError,TypeError,KeyError,ValueError,ArithmeticError,IndexError,RecursionError):return

