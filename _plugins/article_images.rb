# frozen_string_literal: true

# 文章图片的两项自动处理，中英文文章都生效，不改动 Markdown 源文件：
#   1. 没写 alt 的图片，用紧随其后的 figcaption 文字作为 alt（搜索引擎和读屏软件会用到）。
#   2. 没设 image 的文章，取正文第一张图作为分享图，由 _includes/meta.html 读取 share_image。
module ArticleImages
  # 图片与 figcaption 必须在同一个 div / figure 内，避免借用后面别的图的说明
  MISSING_ALT = %r{
    <img\b(?![^>]*\salt=)[^>]*>
    (?=(?:(?!</div>|</figure>|<figcaption).)*<figcaption[^>]*>(?<caption>.*?)</figcaption>)
  }mx
  HTML_COMMENT = /<!--.*?-->/m
  # 社交平台不支持 SVG 分享图
  FIRST_IMAGE = %r{<img\b[^>]*\ssrc="(/images/[^"]+\.(?:webp|png|jpe?g))"}i

  def self.caption_text(html)
    # 去掉标签和公式定界符，只保留可以放进属性的纯文字
    html.gsub(/<[^>]+>/, '').gsub(/\\[()\[\]]/, '').gsub(/\s+/, ' ').strip
        .gsub('"', '&quot;').gsub('<', '&lt;').gsub('>', '&gt;')
  end

  def self.add_alt(html)
    html.gsub(MISSING_ALT) do |tag|
      alt = caption_text(Regexp.last_match[:caption])
      alt.empty? ? tag : tag.sub('<img', %(<img alt="#{alt.gsub('\\') { '\\\\' }}"))
    end
  end

  def self.first_image(markdown)
    markdown.gsub(HTML_COMMENT, '')[FIRST_IMAGE, 1]
  end
end

Jekyll::Hooks.register :documents, :pre_render do |document|
  next unless document.data['layout'] == 'post' && !document.data['image']

  image = ArticleImages.first_image(document.content)
  document.data['share_image'] = image if image
end

Jekyll::Hooks.register :documents, :post_render do |document|
  document.output = ArticleImages.add_alt(document.output) if document.data['layout'] == 'post'
end
