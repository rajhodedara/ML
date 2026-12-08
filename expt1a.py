import numpy as np
import pandas as pd

A = np.array([1,2,3,4,5,6,7,8,9])

print(A)
print(type(A))

B = np.array([[1,2,3],[4,5,6],[7,8,9]])
print(B)

print(type(B))


C = np.array([[[1,2],[3,4],[5,6]],[[7,8],[9,10],[11,12]],[[13,14],[15,16],[17,18]]])
print(C)
print(type(C))

print(A[2])

print(B[2][1])

print(C[1,1,0])

print(C[-1,-1,-1])

print(A[1:6])

print(A[:4])

print(A[2:])


print(B[2][2:4])


fruit = np.array(['Apple','Banana','Mango','Orange'])

A1 = A.reshape(3,3)
print(A1)

C1 = C.reshape(-1)
print(C1)

for i in A:
    print(i)
print("------------------------------------------------------------------")

for i in B:
    for j in i:
        print(j)
print("------------------------------------------------------------------")

for i in C:
    for j in i:
        for k in j:
            print(k)


print("------------------------------------------------------------------")

A3 = 5*A
print(A3)

A3 = np.concatenate((A,A3))
print(A3)


P = np.array([[1,2,3],
[4,5,6]])
Q = np.array([[2, -7, 5],
[-6, 2, 0]])

R = np.multiply(P,Q)
print(R)

P = np.array([[1,2,3],
[4,5,6]])
Q = np.array([[2, -7],
[-6, 2],
[1,5]])

R = np.dot(P,Q)
print(R)

print("------------------------------------------------------------------")
print(np.square(B))
print("------------------------------------------------------------------")

print(np.sum(C))
print("------------------------------------------------------------------")

print(np.reciprocal((np.sqrt((np.exp(C)-1)))))


