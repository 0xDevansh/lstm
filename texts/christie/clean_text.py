with open('texts/christie/combined.txt') as f:
    text_raw = f.read()

text = text_raw.replace('\n\n', '<BR>').replace('\n', ' ').replace('<BR>', '\n\n')

with open('texts/christie/combined_cleaned.txt', 'w+') as f:
    f.write(text)