#使用jieba进行中文分词
import jieba
text ="我爱自然语言处理"
words = jieba.cut(text)
print(list (words))
# 输出：['我’，1爱，‘自然语言’，‘处理
# 添加自定义词典
jieba. add_word("自然语言处理")
words = jieba.cut(text)
print(list (words))
