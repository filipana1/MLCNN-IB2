"""
Created on Fri May 13 16:52:25 2022

@author: pit
"""

# Importing the required modules
from multiprocessing.pool import Pool
import numpy as np
import pandas as pd
#from Levenshtein import distance as lev
from time import time
import csv
start = time()  # metraei o xronos
# parametroi
number_of_attr = 68  # arithmos xaraktiristikon *************
number_of_classes = 174  # arithmos klaseon *************PANTA EINAI 1 LOGO METATROPIS
number_of_colums = 242  # arithmos stilon *************


# getdata() function definition
def getdata(filename):
    with open(filename, 'r') as f:
        # reader = unicodecsv.reader(f,delimiter=',')
        reader = csv.reader(f, delimiter=',')
        return list(reader)


# # Euclidean Distance
def eucledian(p1, p2):
    pa1 = np.array(p1)
    pb1 = np.asarray(pa1, dtype=float)
    print('pb1',pb1)
    # print('pb1',pb1)
    pa2 = np.array(p2)
    pb2 = np.asarray(pa2, dtype=float)
    print('pb2',pb2)
    # print('pb2',pb2)
    dist = np.linalg.norm(pb2 - pb1, axis=1)
    return np.argmin(dist)


def lvd(x, y):
    # Convert the input NumPy arrays to lists
    x_list = x.tolist()
    y_list = y.tolist()

    # Initialize a matrix to store the Levenshtein distances
    m = len(x_list)
    n = len(y_list)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Initialize the first row and column of the matrix
    for i in range(m + 1):
        dp[i][0] = i

    for j in range(n + 1):
        dp[0][j] = j

    # Fill in the matrix using dynamic programming
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if x_list[i - 1] == y_list[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,  # Deletion
                dp[i][j - 1] + 1,  # Insertion
                dp[i - 1][j - 1] + cost  # Substitution
            )

    # The final value in the bottom-right cell of the matrix is the Levenshtein distance
    return dp[m][n]



# Function to calculate CNN
def predict(data_ar):
    flag1 = True  # metabliti termatismou while
    flag2 = False  # mpike sto 1o if
    flag3 = False  # mkike sto elif
    flag4 = False  # mkike sto else
    print('flag1', flag1)
    train_set = pd.DataFrame(data_ar)
    print('train_set\n', train_set)
    cs_set = pd.DataFrame()  # condensing set
    temp = pd.DataFrame()  # temporary set

    while flag1:
        for i in range(0, train_set.shape[0]):
            if (cs_set.shape[0] == 0):
                cs_set = cs_set._append(train_set.iloc[i])
                flag2 = True


            elif (cs_set.shape[0] == 1):

                # A=cs_set.iloc[[0],[number_of_classes,number_of_colums-1]]
                # B=train_set.iloc[[i],[number_of_classes,number_of_colums-1]]
                A = np.array(cs_set.iloc[0, number_of_attr:number_of_colums])  # .reshape(1,number_of_classes)
                A = np.array(A)
                #A =''.join(map(str, A))
                print(A)
                print(type(A))
                #
                B = np.array(train_set.iloc[i, number_of_attr:number_of_colums])  # .reshape(1,number_of_classes)
                B = np.array(B)
                #B = ''.join(map(str, B))
                print(B)
                print(type(B))

                # print("A size", float(A.size))

                lv = lvd(A, B)
                print('lv:', lv)

                if (lv > 13):  # parametros Levenstein**********
                    cs_set = cs_set._append(train_set.iloc[i])
                    flag3 = True


                else:

                    # temp=temp.append(train_set.iloc[i],ignore_index=True)
                    temp = temp._append(train_set.iloc[i])
                    print('temp:', temp)


            else:

                A1 = np.array(train_set.iloc[i, 0:number_of_attr])
                print('Á1:', A1)
                B1 = np.array(cs_set.iloc[:, 0:number_of_attr])
                m_index = eucledian(B1, A1)
                print('index_of_minimum distance:', m_index)
                A2 = np.array(cs_set.iloc[m_index, number_of_attr:number_of_colums])
                #A2 = ''.join(map(str, A2))
                A2 = np.array(A2)
                print(A2)
                B2 = np.array(train_set.iloc[i, number_of_attr:number_of_colums])
                #B2 = ''.join(map(str, B2))
                B2 = np.array(B2)
                print(B2)
                #lv1 = calculate_levenshtein_distance(A2, B2)
                # A2_str = np.array_str(A2)
                # B2_str = np.array_str(B2)
                lv1 = lvd(A2, B2)
                print('lv1:', lv1)
                # kritirio hl
                if (lv1 > 13):  # parametros Levestein**********
                    cs_set = cs_set._append(train_set.iloc[i])
                    flag4 = True


                else:

                    # temp=temp.append(train_set.iloc[i],ignore_index=True)
                    temp = temp._append(train_set.iloc[i])
                    # print('temp:',temp)

        if (flag2 is True or flag3 is True or flag4 is True):
            flag1 = True
            flag2 = False
            flag3 = False
            flag4 = False
            train_set = temp
        else:
            flag1 = False

    length_cs_set = cs_set.shape[0]
    return [cs_set, length_cs_set]

# -------------------------------------------

reduct_rate = 0

def Cnn_Calculate(data_ar, index):
    #reduction_rate_list = []
    final_cs_set = predict(data_ar)
    print(final_cs_set)
    #final_cs_set[0].to_csv("/home/pit/PycharmProjects/CNN_LEVENSTEIN/folds_mcnn_lv" + str(index) + ".csv", header=False,index=False, encoding='utf-8')
    final_cs_set[0].to_csv("/home/pit/PycharmProjects/CNN-LEVENSTHEIN-NEW/CALL500l_norm_tr" + str(index) + "_cnn.csv", header=False,index=False, encoding='utf-8')
    #fold1_cnn.csv
    lenth_train_set = len(data_ar)
    print('lenth_train_set', lenth_train_set)
    reduction_rate = (1 - (final_cs_set[1] / lenth_train_set)) * 100
    total_results.insert(index, reduction_rate)
    return total_results


total_results = []  # lista me apotelesmata tou reduction rate

if __name__ == '__main__':
    data_ar_1 = getdata('d_CALL500_norm_tr1.csv')  # *************
    #data_ar_1_1 = data_ar_1[:len(data_ar_1)//5]  # *************
    #print(data_ar_1_1)
    data_ar_2 = getdata('d_CALL500_norm_tr2.csv')  # *************
    #data_ar_2_1 = data_ar_2[:len(data_ar_2) // 5]  # *************
    data_ar_3 = getdata('d_CALL500_norm_tr3.csv')  # *************
    #data_ar_3_1 = data_ar_3[:len(data_ar_3) // 5]  # *************
    data_ar_4 = getdata('d_CALL500_norm_tr4.csv')  # *************
    #data_ar_4_1 = data_ar_4[:len(data_ar_4) // 5]  # *************
    data_ar_5 = getdata('d_CALL500_norm_tr5.csv')  # *************
    #data_ar_5_1 = data_ar_5[:len(data_ar_5) // 5]  # *************
    pool = Pool(processes=5)
    reduction_rate_list = pool.starmap(Cnn_Calculate, [(data_ar_1, 1),
                                                       (data_ar_2, 2),
                                                       (data_ar_3, 3),
                                                       (data_ar_4, 4),
                                                       (data_ar_5, 5)])
    pool.close()
    pool.join()

    reduction_rate_sum = 0

    reduction_rate_list = [reduction_rate for reduction_rate_l in reduction_rate_list for reduction_rate in reduction_rate_l]
    #reduction_rate_list=reduction_rate_list.append(reduction_rate[1])
    print('Reduction rate_list',reduction_rate_list)
    for r in  reduction_rate_list:  # athroisma ton reduction_rate
        reduction_rate_sum += r

    print(reduction_rate_sum)
    average_reduction_rate = reduction_rate_sum / 5  # mesos oros tou reduction_rate
    print('average_reduction_rate', str(round(average_reduction_rate, 2)) + "%")
    print(f'Time taken to run: {time() / 60 - start / 60} minutes')

# #WRITE IN FILE
# data = [average_reduction_rate, '\n',time() / 60 - start / 60]
# with open('results_MLCNN-LEV.csv', 'w') as file:
#     writer = csv.writer(file, delimiter=' ', escapechar=' ', quoting=csv.QUOTE_NONE)
#     writer.writerow(data)

