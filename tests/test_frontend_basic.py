"""基础页面修复的增量回归；不覆盖主业务验收报告。"""
from html.parser import HTMLParser
from pathlib import Path

from tests.conftest import png


def test_avatar_returns_served_path_and_refreshes_session(ctx):
    actor = ctx.register()
    path = ctx.data(
        'POST', '/upload/avatar', actor,
        files={'file': ('avatar.png', png(), 'image/png')},
    )
    assert path.startswith(f'/imgs/avatars/{actor.id}/')
    assert ctx.client.get(path).status_code == 200
    assert ctx.data('GET', '/user/me', actor)['icon'] == path
    assert ctx.db.one('SELECT icon FROM tb_user WHERE id=:id', {'id': actor.id})['icon'] == path
    ctx.data('PUT', '/user/info', actor, json={'icon': path})
    assert ctx.data('GET', '/user/me', actor)['icon'] == path


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.headings = 0
        self.scripts = []
        self.open_graph = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.headings += tag == 'h1'
        if tag == 'script' and attrs.get('src'):
            self.scripts.append(attrs['src'])
        if tag == 'meta' and attrs.get('property', '').startswith('og:'):
            self.open_graph[attrs['property']] = attrs.get('content', '')


def test_all_pages_have_static_open_graph_metadata():
    frontend = Path(__file__).resolve().parents[1] / 'frontend'
    pages = sorted(frontend.glob('*.html'))
    assert pages, 'frontend 目录下没有 HTML 页面'
    for page in pages:
        parser = PageParser()
        parser.feed(page.read_text(encoding='utf-8'))
        for name in ('og:title', 'og:description', 'og:image'):
            assert parser.open_graph.get(name, '').strip(), (page.name, name)
        image = parser.open_graph['og:image']
        assert image.startswith('/imgs/'), (page.name, image)
        assert (frontend / image.lstrip('/')).is_file(), (page.name, image)


def test_basic_pages_and_their_scripts_are_served(ctx):
    for page in ('messages', 'shop-map', 'info', 'info-edit', 'other-info',
                 'shop-detail', 'blog-detail', 'blog-edit', 'shop-list', 'decision'):
        response = ctx.client.get('/' + page + '.html')
        assert response.status_code == 200, page
        assert '<html lang="zh-CN">' in response.text, page
        parser = PageParser()
        parser.feed(response.text)
        assert parser.headings == 1, page
        for script in parser.scripts:
            assert ctx.client.get(script).status_code == 200, script
        assert '叶小乙' not in response.text
        assert '119条' not in response.text
