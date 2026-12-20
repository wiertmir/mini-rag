# My conclusions

## How to compare two id/name/key sets A and B?

- determine unique set A and B

### Missing ids

- find all elements in unique A which are not in unique B

### Extra ids

- find all elements in unique B which are not in unique A

### Order

- in both A and B extract (preserving the order) two sub sets: common elements
- compare them using `zip`
