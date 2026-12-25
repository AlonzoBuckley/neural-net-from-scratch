import numpy as np

# exercise 1: Make a = 1, 2, 3 and print its shape
# expected output: (3,)
a = np.array([1, 2, 3])
print(a.shape)

#exercise 2: Print a * 2, then a + 10
# expected output: [2 4 6] and [11 12 13]
print(a * 2)
print(a + 10)

# exercise 3: Make b = 4, 5, 6. 
# Find the dot product with a on paper, then use np.dot
# expected output: 32
b = np.array([4,5,6])
print(np.dot(a, b))

#exercise 4: Make M with rows 1, 2, 3 and 4, 5, 6, and print its shape
# expected output: (2, 3)
M = np.array([[1,2,3], [4,5,6]])
print(M.shape)
print(M)

# exercise 5: Print M @ a and work out why
# expected output: [14 32]
W = M @ a
print(W)
'''why: numpy performs the martix muliplication
treating a  as a 3x1 vector and M as a 2x3 matrix, resulting in a 2x1 vector. 
but the result is printed as a 1D array with shape (2,)'''

# exercise 6: Print np.exp(0)
# expected output: 1.0
print(np.exp(0))


#extra work with @
c = np.array([1,2])
print(c @ M)  # expected output: [9 12 15]
# print(a @ M) # expected value error


